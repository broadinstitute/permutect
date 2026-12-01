//! CIGAR operators, elements and strings.

use std::fmt;
use std::str::FromStr;

use anyhow::{Result, anyhow, bail};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CigarOp {
    /// alignment match, which may be a sequence match or mismatch
    M,
    I,
    D,
    /// skipped region of the reference
    N,
    /// soft clip
    S,
    /// hard clip
    H,
    /// padding
    P,
    /// sequence match
    Eq,
    /// sequence mismatch
    X,
}

impl CigarOp {
    /// The operator of an element of htslib's binary CIGAR encoding
    pub fn from_bam(code: u32) -> Result<Self> {
        Ok(match code {
            0 => Self::M,
            1 => Self::I,
            2 => Self::D,
            3 => Self::N,
            4 => Self::S,
            5 => Self::H,
            6 => Self::P,
            7 => Self::Eq,
            8 => Self::X,
            _ => bail!("invalid CIGAR operator code {code}"),
        })
    }

    pub fn consumes_read(self) -> bool {
        matches!(self, Self::M | Self::I | Self::S | Self::Eq | Self::X)
    }

    pub fn consumes_reference(self) -> bool {
        matches!(self, Self::M | Self::D | Self::N | Self::Eq | Self::X)
    }

    /// Does this operator align read bases to reference bases?
    pub fn is_alignment(self) -> bool {
        matches!(self, Self::M | Self::Eq | Self::X)
    }

    pub fn is_clipping(self) -> bool {
        matches!(self, Self::S | Self::H)
    }

    pub fn is_indel(self) -> bool {
        matches!(self, Self::I | Self::D)
    }

    /// htsjdk's real operators: those that align a read with the reference
    fn is_real(self) -> bool {
        matches!(self, Self::M | Self::I | Self::D | Self::N | Self::Eq | Self::X)
    }

    fn symbol(self) -> char {
        match self {
            Self::M => 'M',
            Self::I => 'I',
            Self::D => 'D',
            Self::N => 'N',
            Self::S => 'S',
            Self::H => 'H',
            Self::P => 'P',
            Self::Eq => '=',
            Self::X => 'X',
        }
    }

    fn from_symbol(symbol: char) -> Result<Self> {
        Ok(match symbol {
            'M' => Self::M,
            'I' => Self::I,
            'D' => Self::D,
            'N' => Self::N,
            'S' => Self::S,
            'H' => Self::H,
            'P' => Self::P,
            '=' => Self::Eq,
            'X' => Self::X,
            _ => bail!("invalid CIGAR operator {symbol}"),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CigarElement {
    pub op: CigarOp,
    pub len: usize,
}

impl CigarElement {
    pub fn new(op: CigarOp, len: usize) -> Self {
        Self { op, len }
    }

    /// The number of read bases of the element
    pub fn read_len(&self) -> usize {
        if self.op.consumes_read() { self.len } else { 0 }
    }

    /// The number of reference bases of the element
    pub fn ref_len(&self) -> usize {
        if self.op.consumes_reference() { self.len } else { 0 }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Cigar(pub Vec<CigarElement>);

impl Cigar {
    /// A CIGAR from htslib's binary encoding
    pub fn from_bam(raw: &[u32]) -> Result<Self> {
        raw.iter()
            .map(|&element| Ok(CigarElement::new(CigarOp::from_bam(element & 0xf)?, (element >> 4) as usize)))
            .collect::<Result<_>>()
            .map(Cigar)
    }

    pub fn elements(&self) -> &[CigarElement] {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn first(&self) -> Option<&CigarElement> {
        self.0.first()
    }

    pub fn last(&self) -> Option<&CigarElement> {
        self.0.last()
    }

    /// The number of read bases, including soft clips
    pub fn read_length(&self) -> usize {
        self.0.iter().map(CigarElement::read_len).sum()
    }

    /// The number of reference bases the alignment spans
    pub fn reference_length(&self) -> usize {
        self.0.iter().map(CigarElement::ref_len).sum()
    }

    pub fn contains(&self, op: CigarOp) -> bool {
        self.0.iter().any(|e| e.op == op)
    }

    /// Is this CIGAR valid by htsjdk's rules?  Every element is non-empty; hard clips are only at the ends and soft
    /// clips only at the ends or just inside hard clips; there is a real operator (M, I, D, N, = or X); two insertions
    /// or two deletions have an M, N, = or X between them; and padding is only between real operators.
    pub fn is_valid(&self) -> bool {
        let elements = &self.0;
        let n = elements.len();
        let mut seen_real_operator = false;
        for (i, element) in elements.iter().enumerate() {
            if element.len == 0 {
                return false;
            }
            match element.op {
                CigarOp::H if i != 0 && i != n - 1 => return false,
                CigarOp::S => {
                    let at_end = i == 0 || i == n - 1;
                    let inside_leading_hard_clip =
                        i == 1 && (elements[0].op == CigarOp::H || (n == 3 && elements[2].op == CigarOp::H));
                    let inside_trailing_hard_clip = i + 2 == n && elements[n - 1].op == CigarOp::H;
                    if !(at_end || inside_leading_hard_clip || inside_trailing_hard_clip) {
                        return false;
                    }
                }
                op if op.is_real() => {
                    seen_real_operator = true;
                    if op.is_indel() {
                        for next in &elements[i + 1..] {
                            if (next.op.is_real() && !next.op.is_indel()) || next.op == CigarOp::P {
                                break;
                            } else if next.op == op {
                                return false;
                            }
                        }
                    }
                }
                CigarOp::P
                    if i > 0 && (i == n - 1 || !elements[i - 1].op.is_real() || !elements[i + 1].op.is_real()) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        n == 0 || seen_real_operator
    }

    /// Is this CIGAR good by GATK's rules: valid, with no insertion next to a deletion, and starting and ending, apart
    /// from clips, with something other than a deletion?
    pub fn is_good(&self) -> bool {
        let consecutive_indels = self.0.windows(2).any(|pair| pair[0].op.is_indel() && pair[1].op.is_indel());
        let first_unclipped = self.0.iter().find(|e| !e.op.is_clipping());
        let last_unclipped = self.0.iter().rev().find(|e| !e.op.is_clipping());
        let deletion_at_an_end =
            [first_unclipped, last_unclipped].iter().any(|e| e.is_some_and(|e| e.op == CigarOp::D));
        self.is_valid() && !consecutive_indels && !deletion_at_an_end
    }
}

/// Builds a CIGAR from elements added naively, as GATK's CigarBuilder does: it merges consecutive elements with the same
/// operator, drops empty elements, moves deletions to the left of adjacent insertions and, unless told to keep them,
/// drops deletions at either end of the alignment (next to clips or at the ends of the CIGAR).
#[derive(Debug)]
pub struct CigarBuilder {
    elements: Vec<CigarElement>,
    remove_deletions_at_ends: bool,
    leading_deletion_bases_removed: usize,
    trailing_deletion_bases_removed: usize,
}

impl Default for CigarBuilder {
    fn default() -> Self {
        Self::new(true)
    }
}

impl CigarBuilder {
    pub fn new(remove_deletions_at_ends: bool) -> Self {
        Self {
            elements: Vec::new(),
            remove_deletions_at_ends,
            leading_deletion_bases_removed: 0,
            trailing_deletion_bases_removed: 0,
        }
    }

    pub fn add(&mut self, op: CigarOp, len: usize) -> &mut Self {
        if len == 0 {
            return self;
        }
        let n = self.elements.len();
        let last_op = self.last_op();
        // a deletion at the start, possibly after clips or a leading insertion, is dropped
        if self.remove_deletions_at_ends && op == CigarOp::D {
            let after_clips = last_op.is_none_or(CigarOp::is_clipping);
            let after_leading_insertion =
                last_op == Some(CigarOp::I) && (n == 1 || self.elements[n - 2].op.is_clipping());
            if after_clips || after_leading_insertion {
                self.leading_deletion_bases_removed += len;
                return self;
            }
        }

        match last_op {
            Some(last) if last == op => self.elements[n - 1].len += len,
            Some(last) if op.is_clipping() => {
                // the alignment just ended: drop a deletion, or a deletion before an insertion, at its end
                if self.remove_deletions_at_ends && !last.consumes_read() && !last.is_clipping() {
                    self.trailing_deletion_bases_removed += self.elements[n - 1].len;
                    self.elements[n - 1] = CigarElement::new(op, len);
                } else if self.remove_deletions_at_ends && self.last_two_are_deletion_and_insertion() {
                    self.trailing_deletion_bases_removed += self.elements[n - 2].len;
                    self.elements[n - 2] = self.elements[n - 1];
                    self.elements[n - 1] = CigarElement::new(op, len);
                } else {
                    self.elements.push(CigarElement::new(op, len));
                }
            }
            Some(CigarOp::I) if op == CigarOp::D => {
                // deletions go before adjacent insertions, merging with a deletion already there
                if n > 1 && self.elements[n - 2].op == CigarOp::D {
                    self.elements[n - 2].len += len;
                } else {
                    self.elements.insert(n - 1, CigarElement::new(op, len));
                }
            }
            _ => self.elements.push(CigarElement::new(op, len)),
        }
        self
    }

    pub fn add_element(&mut self, element: CigarElement) -> &mut Self {
        self.add(element.op, element.len)
    }

    pub fn add_all<'a>(&mut self, elements: impl IntoIterator<Item = &'a CigarElement>) -> &mut Self {
        for element in elements {
            self.add_element(*element);
        }
        self
    }

    fn last_op(&self) -> Option<CigarOp> {
        self.elements.last().map(|element| element.op)
    }

    fn last_two_are_deletion_and_insertion(&self) -> bool {
        matches!(self.elements[..], [.., CigarElement { op: CigarOp::D, .. }, CigarElement { op: CigarOp::I, .. }])
    }

    /// The CIGAR, without trailing deletions unless they are kept
    pub fn make(self) -> Cigar {
        self.make_and_count_removed_deletions().cigar
    }

    /// The CIGAR and the numbers of leading and trailing deletion bases that were dropped, which callers need to
    /// keep track of alignment starts and ends
    pub fn make_and_count_removed_deletions(mut self) -> BuiltCigar {
        let mut trailing_deletion_bases_removed = self.trailing_deletion_bases_removed;
        if self.remove_deletions_at_ends {
            if self.last_op() == Some(CigarOp::D) {
                trailing_deletion_bases_removed += self.elements.pop().map_or(0, |element| element.len);
            } else if self.last_two_are_deletion_and_insertion() {
                let n = self.elements.len();
                trailing_deletion_bases_removed += self.elements.remove(n - 2).len;
            }
        }
        BuiltCigar {
            cigar: Cigar(self.elements),
            leading_deletion_bases_removed: self.leading_deletion_bases_removed,
            trailing_deletion_bases_removed,
        }
    }
}

/// A CIGAR from a [`CigarBuilder`], with the numbers of deletion bases dropped from its ends
#[derive(Debug)]
pub struct BuiltCigar {
    pub cigar: Cigar,
    pub leading_deletion_bases_removed: usize,
    pub trailing_deletion_bases_removed: usize,
}

impl fmt::Display for Cigar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return write!(f, "*");
        }
        for element in &self.0 {
            write!(f, "{}{}", element.len, element.op.symbol())?;
        }
        Ok(())
    }
}

impl FromStr for Cigar {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        if text == "*" {
            return Ok(Cigar::default());
        }
        let mut elements = Vec::new();
        let mut length = String::new();
        for symbol in text.chars() {
            if symbol.is_ascii_digit() {
                length.push(symbol);
            } else {
                let len = length.parse().map_err(|_| anyhow!("invalid CIGAR {text}"))?;
                elements.push(CigarElement::new(CigarOp::from_symbol(symbol)?, len));
                length.clear();
            }
        }
        if !length.is_empty() {
            bail!("invalid CIGAR {text}");
        }
        Ok(Cigar(elements))
    }
}

/// The indel right after the element at an index, as GATK's pileup elements report it at the element's last base: the
/// next element on the genome (an M, =, X or D) if it is a deletion and the element itself isn't one, or else the next
/// element if it is an insertion
pub fn indel_after(elements: &[CigarElement], k: usize) -> Option<CigarElement> {
    let next_on_genome = elements[k + 1..].iter().find(|element| element.op.is_alignment() || element.op == CigarOp::D);
    match next_on_genome {
        Some(&deletion) if deletion.op == CigarOp::D && elements[k].op != CigarOp::D => Some(deletion),
        _ => elements.get(k + 1).filter(|next| next.op == CigarOp::I).copied(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cigar(text: &str) -> Cigar {
        text.parse().unwrap()
    }

    #[test]
    fn parsing_and_lengths() {
        let c = cigar("2H3S10M2I5M3D4M1N2S");
        assert_eq!(c.to_string(), "2H3S10M2I5M3D4M1N2S");
        assert_eq!(c.read_length(), 3 + 10 + 2 + 5 + 4 + 2);
        assert_eq!(c.reference_length(), 10 + 5 + 3 + 4 + 1);
        assert!("10Q".parse::<Cigar>().is_err());
        assert!("10M5".parse::<Cigar>().is_err());
    }

    #[test]
    fn bam_encoding() {
        let raw = [(10 << 4), (2 << 4) | 1, (5 << 4) | 4];
        assert_eq!(Cigar::from_bam(&raw).unwrap(), cigar("10M2I5S"));
    }

    fn build(elements: &str, remove_deletions_at_ends: bool) -> Cigar {
        let mut builder = CigarBuilder::new(remove_deletions_at_ends);
        builder.add_all(cigar(elements).elements());
        builder.make()
    }

    #[test]
    fn builder_merges_and_standardizes() {
        assert_eq!(build("3M4M", true), cigar("7M"));
        assert_eq!(build("10M0I5M", true), cigar("15M"));
        assert_eq!(build("10D10M", true), cigar("10M"));
        assert_eq!(build("10M10D", true), cigar("10M"));
        assert_eq!(build("10M10D", false), cigar("10M10D"));
        assert_eq!(build("3S2D10M", true), cigar("3S10M"));
        assert_eq!(build("10M1I10D10M", true), cigar("10M10D1I10M"));
        assert_eq!(build("10M2D1I3D10M", true), cigar("10M5D1I10M"));
        assert_eq!(build("2I3D10M", true), cigar("2I10M"));
        assert_eq!(build("10M3D2I", true), cigar("10M2I"));
        assert_eq!(build("10M3D2S", true), cigar("10M2S"));
        assert_eq!(build("10M3D2I2S", true), cigar("10M2I2S"));
    }

    #[test]
    fn builder_counts_removed_deletions() {
        let mut builder = CigarBuilder::default();
        builder.add_all(cigar("3S2D10I7D10M4D").elements());
        let built = builder.make_and_count_removed_deletions();
        assert_eq!(built.cigar, cigar("3S10I10M"));
        assert_eq!(built.leading_deletion_bases_removed, 9);
        assert_eq!(built.trailing_deletion_bases_removed, 4);
    }

    #[test]
    fn validity() {
        for valid in ["10M", "5M2H", "5S10M5S", "2H5S10M5S2H", "5M2I5M", "5M2I3D5M", "5M1P2I5M"] {
            assert!(cigar(valid).is_valid(), "{valid} should be valid");
        }
        for invalid in ["5M2H5M", "5M5S5M", "10S", "5S3H", "5M2I2I5M", "5M2D1I2D5M", "0M", "5M1P"] {
            assert!(!cigar(invalid).is_valid(), "{invalid} should be invalid");
        }
    }

    #[test]
    fn goodness() {
        assert!(cigar("5S10M2D10M3S").is_good());
        assert!(!cigar("10M2I3D10M").is_good());
        assert!(!cigar("5S2D10M").is_good());
        assert!(!cigar("10M2D2H").is_good());
        assert!(!cigar("5M5S5M").is_good());
    }

    #[test]
    fn indels_after_elements() {
        let indel_after = |text: &str, k| indel_after(cigar(text).elements(), k);
        let (deletion, insertion) =
            (|len| Some(CigarElement::new(CigarOp::D, len)), |len| Some(CigarElement::new(CigarOp::I, len)));
        assert_eq!(indel_after("5M3D5M", 0), deletion(3));
        assert_eq!(indel_after("5M2I5M", 0), insertion(2));
        // a deletion after an insertion is reported, unless the element is itself a deletion
        assert_eq!(indel_after("5M2I3D5M", 0), deletion(3));
        assert_eq!(indel_after("5M2D2I5M", 1), insertion(2));
        assert_eq!(indel_after("5M2D2I3D5M", 1), insertion(2));
        assert_eq!(indel_after("5M2I5M3D5M", 0), insertion(2));
        // skips and clips aren't on the genome
        assert_eq!(indel_after("5M10N3D5M", 0), deletion(3));
        assert_eq!(indel_after("5M10N5M", 0), None);
        assert_eq!(indel_after("5M5S", 0), None);
        assert_eq!(indel_after("5M", 0), None);
    }
}
