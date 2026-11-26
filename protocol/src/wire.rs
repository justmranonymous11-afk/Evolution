//! Fixed-width sampled scalar frames. Channel and schema define physical units.
use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[repr(u8)]
pub enum Channel {
    Orbital = 1,
    Macro,
    Geology,
    Weather,
    Microscopy,
    Acoustic,
    Predictive,
}
impl TryFrom<u8> for Channel {
    type Error = &'static str;
    fn try_from(x: u8) -> Result<Self, Self::Error> {
        use Channel::*;
        [
            Orbital, Macro, Geology, Weather, Microscopy, Acoustic, Predictive,
        ]
        .get(x.wrapping_sub(1) as usize)
        .copied()
        .ok_or("unknown channel")
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub id: u32,
    pub value: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub channel: Channel,
    pub world: u32,
    pub tick: u64,
    pub samples: Vec<Sample>,
}
pub const MAX_SAMPLES: usize = 4096;
impl Frame {
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        if self.samples.len() > MAX_SAMPLES {
            return Err("sample limit");
        }
        let mut b = Vec::with_capacity(24 + self.samples.len() * 12);
        b.extend_from_slice(b"GNS2");
        b.extend([1, self.channel as u8, 0, 0]);
        b.extend(self.world.to_le_bytes());
        b.extend(self.tick.to_le_bytes());
        b.extend((self.samples.len() as u32).to_le_bytes());
        for s in &self.samples {
            if !s.value.is_finite() {
                return Err("nonfinite sample");
            }
            b.extend(s.id.to_le_bytes());
            b.extend(s.value.to_le_bytes())
        }
        Ok(b)
    }
    pub fn decode(b: &[u8]) -> Result<Self, &'static str> {
        if b.len() < 24 || &b[..4] != b"GNS2" || b[4] != 1 || b[6..8] != [0, 0] {
            return Err("invalid header");
        }
        let channel = b[5].try_into()?;
        let world = u32::from_le_bytes(b[8..12].try_into().unwrap());
        let tick = u64::from_le_bytes(b[12..20].try_into().unwrap());
        let count = u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize;
        if count > MAX_SAMPLES || b.len() != 24 + 12 * count {
            return Err("invalid length");
        }
        let mut samples = Vec::with_capacity(count);
        for x in b[24..].chunks_exact(12) {
            let value = f64::from_le_bytes(x[4..].try_into().unwrap());
            if !value.is_finite() {
                return Err("nonfinite sample");
            }
            samples.push(Sample {
                id: u32::from_le_bytes(x[..4].try_into().unwrap()),
                value,
            })
        }
        Ok(Self {
            channel,
            world,
            tick,
            samples,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vectors() {
        for b in [
            include_bytes!("../golden_vectors/orbital.bin").as_slice(),
            include_bytes!("../golden_vectors/empty.bin").as_slice(),
        ] {
            let f = Frame::decode(b).unwrap();
            assert_eq!(f.encode().unwrap(), b);
            for n in 0..b.len() {
                assert!(Frame::decode(&b[..n]).is_err())
            }
        }
        let f = Frame::decode(include_bytes!("../golden_vectors/orbital.bin")).unwrap();
        assert_eq!(
            (f.channel, f.tick, f.world, f.samples[1].value),
            (Channel::Orbital, (1u64 << 54) + 3, 7, -1.25)
        )
    }
}
