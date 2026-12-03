//! Processing jobs on worker threads while consuming their results in the order the jobs were submitted, so that output
//! is the same with any number of threads.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel, sync_channel};

use anyhow::{Result, anyhow};

/// Jobs waiting for a worker, per worker thread
const QUEUED_JOBS_PER_THREAD: usize = 4;

/// Run `produce`, which submits jobs through the function it's given, while `threads` workers process the jobs, each
/// with its own state from `make_state`, and pass the results to `consume` in the order the jobs were submitted.  With one
/// thread everything runs on the calling thread.
pub fn run_ordered<J, R, S>(
    threads: usize,
    make_state: impl Fn() -> Result<S> + Sync,
    process: impl Fn(&mut S, J) -> Result<R> + Sync,
    produce: impl FnOnce(&mut dyn FnMut(J) -> Result<()>) -> Result<()>,
    mut consume: impl FnMut(R) -> Result<()>,
) -> Result<()>
where
    J: Send,
    R: Send,
{
    assert!(threads > 0, "at least one thread is needed");
    if threads == 1 {
        let mut state = make_state()?;
        return produce(&mut |job| consume(process(&mut state, job)?));
    }

    let (job_sender, job_receiver) = sync_channel::<(u64, J)>(threads * QUEUED_JOBS_PER_THREAD);
    let job_receiver = Mutex::new(job_receiver);
    std::thread::scope(|scope| {
        let (result_sender, result_receiver) = channel::<(u64, Result<R>)>();
        for _ in 0..threads {
            let (jobs, results, make_state, process) = (&job_receiver, result_sender.clone(), &make_state, &process);
            scope.spawn(move || work(jobs, results, make_state, process));
        }
        drop(result_sender);

        let mut collector = Collector { results: result_receiver, pending: BTreeMap::new(), next: 0, submitted: 0 };
        let produced = produce(&mut |job| {
            job_sender.send((collector.submitted, job)).map_err(|_| anyhow!("the workers stopped"))?;
            collector.submitted += 1;
            collector.consume_ready(&mut consume)
        });
        drop(job_sender);
        produced?;
        collector.consume_all(&mut consume)
    })
}

/// Process jobs until none are left, sending each result with the job's number
fn work<J, R, S>(
    jobs: &Mutex<Receiver<(u64, J)>>,
    results: Sender<(u64, Result<R>)>,
    make_state: &impl Fn() -> Result<S>,
    process: &impl Fn(&mut S, J) -> Result<R>,
) {
    let mut state = match make_state() {
        Ok(state) => Some(state),
        Err(error) => {
            // report the failure as the result of the first job this worker takes
            let Ok((number, _)) = next_job(jobs) else { return };
            let _ = results.send((number, Err(error)));
            None
        }
    };
    while let Ok((number, job)) = next_job(jobs) {
        let result = match &mut state {
            Some(state) => process(state, job),
            None => Err(anyhow!("the worker couldn't start")),
        };
        if results.send((number, result)).is_err() {
            return;
        }
    }
}

fn next_job<J>(jobs: &Mutex<Receiver<(u64, J)>>) -> Result<(u64, J), std::sync::mpsc::RecvError> {
    jobs.lock().expect("a worker panicked while waiting for a job").recv()
}

/// The results that have arrived out of order, and the number of the next to consume
struct Collector<R> {
    results: Receiver<(u64, Result<R>)>,
    pending: BTreeMap<u64, Result<R>>,
    next: u64,
    submitted: u64,
}

impl<R> Collector<R> {
    /// Consume the results that have arrived, as far as they are in order
    fn consume_ready(&mut self, consume: &mut impl FnMut(R) -> Result<()>) -> Result<()> {
        loop {
            match self.results.try_recv() {
                Ok((number, result)) => {
                    self.pending.insert(number, result);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(anyhow!("the workers stopped")),
            }
        }
        self.consume_pending(consume)
    }

    /// Wait for and consume every result still to come
    fn consume_all(&mut self, consume: &mut impl FnMut(R) -> Result<()>) -> Result<()> {
        while self.next < self.submitted {
            if !self.pending.contains_key(&self.next) {
                let (number, result) = self.results.recv().map_err(|_| anyhow!("the workers stopped"))?;
                self.pending.insert(number, result);
            }
            self.consume_pending(consume)?;
        }
        Ok(())
    }

    fn consume_pending(&mut self, consume: &mut impl FnMut(R) -> Result<()>) -> Result<()> {
        while let Some(result) = self.pending.remove(&self.next) {
            self.next += 1;
            consume(result?)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn squares(threads: usize, count: u64) -> Vec<u64> {
        let mut results = Vec::new();
        run_ordered(
            threads,
            || Ok(0u64),
            |jobs_done, job: u64| {
                *jobs_done += 1;
                // later jobs finish sooner, so results arrive out of order
                std::thread::sleep(std::time::Duration::from_micros((count - job) * 10));
                Ok(job * job)
            },
            |submit| (0..count).try_for_each(submit),
            |result| {
                results.push(result);
                Ok(())
            },
        )
        .unwrap();
        results
    }

    #[test]
    fn results_come_in_order() {
        let expected: Vec<u64> = (0..200).map(|n| n * n).collect();
        assert_eq!(squares(1, 200), expected);
        assert_eq!(squares(4, 200), expected);
    }

    #[test]
    fn errors_stop_the_run() {
        let result = run_ordered(
            3,
            || Ok(()),
            |_, job: u32| if job == 17 { Err(anyhow!("job 17 failed")) } else { Ok(job) },
            |submit| (0..100).try_for_each(submit),
            |_| Ok(()),
        );
        assert!(result.unwrap_err().to_string().contains("job 17"));
    }
}
