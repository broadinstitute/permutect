//! The linear congruential generator of `java.util.Random`, so that random choices such as downsampling can follow
//! GATK's, which seeds every generator with the same fixed seed.

/// GATK's seed for its random generators
pub const GATK_SEED: u64 = 47_382_911;

const MULTIPLIER: u64 = 0x5_DEEC_E66D;
const ADDEND: u64 = 0xB;
const MASK: u64 = (1 << 48) - 1;

#[derive(Clone, Debug)]
pub struct JavaRandom {
    seed: u64,
}

impl Default for JavaRandom {
    fn default() -> Self {
        Self::new(GATK_SEED)
    }
}

impl JavaRandom {
    pub fn new(seed: u64) -> Self {
        Self { seed: (seed ^ MULTIPLIER) & MASK }
    }

    fn next(&mut self, bits: u32) -> i32 {
        self.seed = (self.seed.wrapping_mul(MULTIPLIER).wrapping_add(ADDEND)) & MASK;
        (self.seed >> (48 - bits)) as i32
    }

    /// A uniform integer in `[0, bound)`
    pub fn next_int(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive");
        if bound & (bound - 1) == 0 {
            return ((bound as i64 * self.next(31) as i64) >> 31) as i32;
        }
        loop {
            let bits = self.next(31);
            let value = bits % bound;
            // reject values from the incomplete last block of the range, where Java's int arithmetic overflows
            if bits.wrapping_sub(value).wrapping_add(bound - 1) >= 0 {
                return value;
            }
        }
    }

    /// A uniform double in `[0, 1)`
    pub fn next_double(&mut self) -> f64 {
        let high = (self.next(26) as i64) << 27;
        let low = self.next(27) as i64;
        (high + low) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_java_util_random() {
        // new java.util.Random(42): nextInt(10) x 3, then nextDouble()
        let mut random = JavaRandom::new(42);
        assert_eq!([random.next_int(10), random.next_int(10), random.next_int(10)], [0, 3, 8]);
        // new java.util.Random(42).nextDouble()
        assert!((JavaRandom::new(42).next_double() - 0.7275636800328681).abs() < 1e-16);
        // a power-of-two bound takes the high bits: new java.util.Random(42).nextInt(16)
        assert_eq!(JavaRandom::new(42).next_int(16), 11);
        // new java.util.Random(47382911).nextInt(1000000007)
        assert_eq!(JavaRandom::default().next_int(1_000_000_007), 528_640_179);
    }
}
