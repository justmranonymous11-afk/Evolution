//! Host intracellular infection state, 8-slot adaptive pattern memory, autoimmunity,
//! stress-excised latency, horizontal gene transduction, and commensal microbiome.

use crate::affinity::{
    best_binding_affinity, host_catalytic_efficiencies, infection_probability, is_self_reactive,
    memory_affinity, DEFAULT_CATALYTIC_OPTIMA,
};
use crate::field::ParticleField;
use crate::strain::{
    draw_f64, flip_k_bits, StrainArena, StrainArenaAccess, DEFAULT_PACKAGE_PROB,
};
use protocol::chemistry::{Ledger, Pool, Species};
use protocol::{draw, DeathCause, GeneLocus, Genome};
use serde::{Deserialize, Serialize};

/// Maximum concurrent active/latent infections per host.
pub const MAX_HOST_INFECTIONS: usize = 4;

/// Number of 64-bit adaptive pattern-memory receptor slots per host.
pub const MEMORY_SLOTS: usize = 8;

/// Number of commensal microbiome guild slots per host.
pub const MICROBIOME_SLOTS: usize = 4;

/// Minimum residual host biomass kept intact during non-rupture viral hijacking.
pub const MIN_HOST_BIOMASS: i64 = 4;

/// Host biomass at or below which viral lysis or autoimmunity is flagged lethal.
pub const LETHAL_BIOMASS_THRESHOLD: i64 = 8;

/// Default micromole packet mass excised de novo from host `Living` -> `Particles`.
pub const EXCISE_MASS_UMOL: i64 = 4;

/// Probability that carried cargo splices into host genome on infection entry.
pub const P_SPLICE_ENTRY: f64 = 0.25;

/// Probability that carried cargo splices into host genome upon infection clearance.
pub const P_SPLICE_CLEAR: f64 = 0.25;

/// Deterministic stochastic integer rounding of a non-negative real quantity `x`.
#[inline]
fn stoch_round(x: f64, u: f64) -> i64 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    if x >= 9_223_372_036_854_775_808.0 {
        return i64::MAX;
    }
    let fl = libm::floor(x);
    let whole = fl as i64;
    if fl >= 4_503_599_627_370_496.0 {
        return whole;
    }
    let frac = x - fl;
    if frac > 0.0 && u < frac {
        whole.saturating_add(1)
    } else {
        whole
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigUint {
    limbs: Vec<u64>,
}

impl BigUint {
    const POW5_27: u64 = 7_450_580_596_923_828_125; // 5^27 < 2^63

    #[inline]
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    #[inline]
    fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self { limbs: vec![v] }
        }
    }

    #[inline]
    fn from_u128(v: u128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        if hi == 0 {
            Self { limbs: vec![lo] }
        } else {
            Self { limbs: vec![lo, hi] }
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    fn trim(&mut self) {
        while matches!(self.limbs.last(), Some(&0)) {
            self.limbs.pop();
        }
    }

    #[inline]
    fn bit_len(&self) -> usize {
        let Some(&top) = self.limbs.last() else {
            return 0;
        };
        (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize)
    }

    #[inline]
    fn trailing_zeros(&self) -> usize {
        for (idx, &limb) in self.limbs.iter().enumerate() {
            if limb != 0 {
                return idx * 64 + limb.trailing_zeros() as usize;
            }
        }
        0
    }

    fn cmp_val(&self, other: &Self) -> core::cmp::Ordering {
        let len_ord = self.limbs.len().cmp(&other.limbs.len());
        if len_ord != core::cmp::Ordering::Equal {
            return len_ord;
        }
        for i in (0..self.limbs.len()).rev() {
            let ord = self.limbs[i].cmp(&other.limbs[i]);
            if ord != core::cmp::Ordering::Equal {
                return ord;
            }
        }
        core::cmp::Ordering::Equal
    }

    fn shl(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 64;
        let bit_shift = (bits % 64) as u32;
        let mut out = vec![0u64; word_shift + self.limbs.len()];
        if bit_shift == 0 {
            out[word_shift..].copy_from_slice(&self.limbs);
            return Self { limbs: out };
        }
        let mut carry = 0u64;
        let rshift = 64 - bit_shift;
        for (i, &limb) in self.limbs.iter().enumerate() {
            out[word_shift + i] = (limb << bit_shift) | carry;
            carry = limb >> rshift;
        }
        if carry != 0 {
            out.push(carry);
        }
        Self { limbs: out }
    }

    fn shr_assign(&mut self, bits: usize) {
        if self.is_zero() || bits == 0 {
            return;
        }
        let word_shift = bits / 64;
        if word_shift >= self.limbs.len() {
            self.limbs.clear();
            return;
        }
        if word_shift > 0 {
            self.limbs.drain(0..word_shift);
        }
        let bit_shift = (bits % 64) as u32;
        if bit_shift > 0 {
            let lshift = 64 - bit_shift;
            let len = self.limbs.len();
            for i in 0..len {
                let lo = self.limbs[i] >> bit_shift;
                let hi = if i + 1 < len {
                    self.limbs[i + 1] << lshift
                } else {
                    0
                };
                self.limbs[i] = lo | hi;
            }
        }
        self.trim();
    }

    #[inline]
    fn shr1_assign(&mut self) {
        let mut carry = 0u64;
        for i in (0..self.limbs.len()).rev() {
            let cur = self.limbs[i];
            self.limbs[i] = (cur >> 1) | carry;
            carry = cur << 63;
        }
        self.trim();
    }

    fn add_assign(&mut self, other: &Self) {
        if other.is_zero() {
            return;
        }
        let max_len = self.limbs.len().max(other.limbs.len());
        if self.limbs.len() < max_len {
            self.limbs.resize(max_len, 0);
        }
        let mut carry = 0u128;
        for i in 0..max_len {
            let b = if i < other.limbs.len() {
                other.limbs[i]
            } else {
                0
            };
            let sum = u128::from(self.limbs[i]) + u128::from(b) + carry;
            self.limbs[i] = sum as u64;
            carry = sum >> 64;
        }
        if carry != 0 {
            self.limbs.push(carry as u64);
        }
    }

    fn sub_assign(&mut self, other: &Self) {
        debug_assert!(self.cmp_val(other) != core::cmp::Ordering::Less);
        if other.is_zero() {
            return;
        }
        let mut borrow = 0u128;
        for i in 0..self.limbs.len() {
            let a = u128::from(self.limbs[i]);
            let b = if i < other.limbs.len() {
                u128::from(other.limbs[i])
            } else {
                0
            };
            let sub = b + borrow;
            if a >= sub {
                self.limbs[i] = (a - sub) as u64;
                borrow = 0;
            } else {
                self.limbs[i] = (((1u128 << 64) + a) - sub) as u64;
                borrow = 1;
            }
        }
        debug_assert_eq!(borrow, 0);
        self.trim();
    }

    fn mul_u64_assign(&mut self, factor: u64) {
        if self.is_zero() || factor == 0 {
            self.limbs.clear();
            return;
        }
        if factor == 1 {
            return;
        }
        let f = u128::from(factor);
        let mut carry = 0u128;
        for limb in &mut self.limbs {
            let prod = u128::from(*limb) * f + carry;
            *limb = prod as u64;
            carry = prod >> 64;
        }
        while carry != 0 {
            self.limbs.push(carry as u64);
            carry >>= 64;
        }
    }

    fn mul_pow5_assign(&mut self, mut k: u32) {
        if self.is_zero() || k == 0 {
            return;
        }
        while k >= 27 {
            self.mul_u64_assign(Self::POW5_27);
            k -= 27;
        }
        if k > 0 {
            self.mul_u64_assign(5u64.pow(k));
        }
    }

    #[inline]
    fn pow5(k: u32) -> Self {
        let mut out = Self::from_u64(1);
        out.mul_pow5_assign(k);
        out
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let au = u128::from(a);
            let mut carry = 0u128;
            for (j, &b) in other.limbs.iter().enumerate() {
                let acc = u128::from(out[i + j]) + au * u128::from(b) + carry;
                out[i + j] = acc as u64;
                carry = acc >> 64;
            }
            out[i + other.limbs.len()] = (u128::from(out[i + other.limbs.len()]) + carry) as u64;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn rem_u64(&self, d: u64) -> u64 {
        debug_assert!(d > 0);
        let d128 = u128::from(d);
        let mut rem = 0u128;
        for &limb in self.limbs.iter().rev() {
            rem = ((rem << 64) | u128::from(limb)) % d128;
        }
        rem as u64
    }

    fn div_exact_u64_assign(&mut self, d: u64) {
        debug_assert!(d > 0);
        let d128 = u128::from(d);
        let mut rem = 0u128;
        for limb in self.limbs.iter_mut().rev() {
            let cur = (rem << 64) | u128::from(*limb);
            *limb = (cur / d128) as u64;
            rem = cur % d128;
        }
        debug_assert_eq!(rem, 0);
        self.trim();
    }
}

/// Exact non-negative rational value `num / (2^p2 * 5^p5)` with arbitrary precision.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DecDyadic {
    num: BigUint,
    p2: u32,
    p5: u32,
}

impl DecDyadic {
    #[inline]
    fn zero() -> Self {
        Self {
            num: BigUint::zero(),
            p2: 0,
            p5: 0,
        }
    }

    #[inline]
    fn from_u64(v: u64) -> Self {
        Self {
            num: BigUint::from_u64(v),
            p2: 0,
            p5: 0,
        }
    }

    #[inline]
    fn from_u128(v: u128) -> Self {
        Self {
            num: BigUint::from_u128(v),
            p2: 0,
            p5: 0,
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    fn normalize(&mut self) {
        if self.num.is_zero() {
            self.p2 = 0;
            self.p5 = 0;
            return;
        }
        if self.p2 > 0 {
            let tz = self.num.trailing_zeros();
            let drop2 = tz.min(self.p2 as usize);
            if drop2 > 0 {
                self.num.shr_assign(drop2);
                self.p2 -= drop2 as u32;
            }
        }
        while self.p5 > 0 && self.num.rem_u64(5) == 0 {
            self.num.div_exact_u64_assign(5);
            self.p5 -= 1;
        }
    }

    fn from_f32_nonneg(x: f32) -> Self {
        if !x.is_finite() || x <= 0.0 {
            return Self::zero();
        }
        let bits = x.to_bits();
        let raw_exp = (bits >> 23) & 0xFF;
        let frac = bits & ((1u32 << 23) - 1);
        let (mut mant, mut exp2) = if raw_exp == 0 {
            (u64::from(frac), -149i32)
        } else {
            (u64::from((1u32 << 23) | frac), (raw_exp as i32) - 150)
        };
        let tz = mant.trailing_zeros();
        mant >>= tz;
        exp2 += tz as i32;
        if exp2 >= 0 {
            Self {
                num: BigUint::from_u64(mant).shl(exp2 as usize),
                p2: 0,
                p5: 0,
            }
        } else {
            Self {
                num: BigUint::from_u64(mant),
                p2: (-exp2) as u32,
                p5: 0,
            }
        }
    }

    fn from_f64_nonneg(x: f64) -> Self {
        if !x.is_finite() || x <= 0.0 {
            return Self::zero();
        }
        let bits = x.to_bits();
        let raw_exp = (bits >> 52) & 0x7FF;
        let frac = bits & ((1u64 << 52) - 1);
        let (mut mant, mut exp2) = if raw_exp == 0 {
            (frac, -1074i32)
        } else {
            ((1u64 << 52) | frac, (raw_exp as i32) - 1075)
        };
        let tz = mant.trailing_zeros();
        mant >>= tz;
        exp2 += tz as i32;
        if exp2 >= 0 {
            Self {
                num: BigUint::from_u64(mant).shl(exp2 as usize),
                p2: 0,
                p5: 0,
            }
        } else {
            Self {
                num: BigUint::from_u64(mant),
                p2: (-exp2) as u32,
                p5: 0,
            }
        }
    }

    fn from_f64_atp_uj(atp: f64) -> Self {
        let mut d = Self::from_f64_nonneg(atp);
        if d.is_zero() {
            return d;
        }
        d.num.mul_u64_assign(125);
        if d.p2 >= 3 {
            d.p2 -= 3;
        } else {
            let sh = (3 - d.p2) as usize;
            d.num = d.num.shl(sh);
            d.p2 = 0;
        }
        d.normalize();
        d
    }

    fn align_pair(a: &Self, b: &Self) -> (BigUint, BigUint, u32, u32) {
        let p2 = a.p2.max(b.p2);
        let p5 = a.p5.max(b.p5);
        let mut na = a.num.shl((p2 - a.p2) as usize);
        na.mul_pow5_assign(p5 - a.p5);
        let mut nb = b.num.shl((p2 - b.p2) as usize);
        nb.mul_pow5_assign(p5 - b.p5);
        (na, nb, p2, p5)
    }

    fn cmp_val(&self, other: &Self) -> core::cmp::Ordering {
        if self.is_zero() && other.is_zero() {
            return core::cmp::Ordering::Equal;
        }
        if self.is_zero() {
            return core::cmp::Ordering::Less;
        }
        if other.is_zero() {
            return core::cmp::Ordering::Greater;
        }
        let (na, nb, _, _) = Self::align_pair(self, other);
        na.cmp_val(&nb)
    }

    fn add(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let (mut na, nb, p2, p5) = Self::align_pair(self, other);
        na.add_assign(&nb);
        let mut out = Self { num: na, p2, p5 };
        out.normalize();
        out
    }

    fn saturating_sub(&self, other: &Self) -> Self {
        if other.is_zero() {
            return self.clone();
        }
        if self.is_zero() {
            return Self::zero();
        }
        let (mut na, nb, p2, p5) = Self::align_pair(self, other);
        if na.cmp_val(&nb) != core::cmp::Ordering::Greater {
            return Self::zero();
        }
        na.sub_assign(&nb);
        let mut out = Self { num: na, p2, p5 };
        out.normalize();
        out
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = Self {
            num: self.num.mul(&other.num),
            p2: self.p2 + other.p2,
            p5: self.p5 + other.p5,
        };
        out.normalize();
        out
    }

    fn mul_u64(&self, factor: u64) -> Self {
        if self.is_zero() || factor == 0 {
            return Self::zero();
        }
        if factor == 1 {
            return self.clone();
        }
        let mut out = self.clone();
        out.num.mul_u64_assign(factor);
        out.normalize();
        out
    }

    fn div_pow2_pow5(&self, add_p2: u32, add_p5: u32) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let mut out = Self {
            num: self.num.clone(),
            p2: self.p2 + add_p2,
            p5: self.p5 + add_p5,
        };
        out.normalize();
        out
    }

    #[inline]
    fn div_1000(&self) -> Self {
        self.div_pow2_pow5(3, 3)
    }

    fn min_u64(&self, cap: u64) -> Self {
        let cap_r = Self::from_u64(cap);
        if self.cmp_val(&cap_r) == core::cmp::Ordering::Greater {
            cap_r
        } else {
            self.clone()
        }
    }

    fn floor_log2(&self) -> Option<i64> {
        if self.is_zero() {
            return None;
        }
        let d_odd = BigUint::pow5(self.p5);
        let d0 = (self.num.bit_len() as i64) - (d_odd.bit_len() as i64);
        let ge = if d0 >= 0 {
            self.num.cmp_val(&d_odd.shl(d0 as usize)) != core::cmp::Ordering::Less
        } else {
            self.num.shl((-d0) as usize).cmp_val(&d_odd) != core::cmp::Ordering::Less
        };
        let k = if ge { d0 } else { d0 - 1 };
        Some(k - i64::from(self.p2))
    }

    fn to_f64_rne(&self) -> f64 {
        let Some(mut e) = self.floor_log2() else {
            return 0.0;
        };
        if e > 1023 {
            return f64::INFINITY;
        }
        if e < -1075 {
            return 0.0;
        }
        let is_subnormal = e < -1022;
        let s = if is_subnormal { -1074 } else { e - 52 };
        let shift = -i64::from(self.p2) - s;
        let d_odd = BigUint::pow5(self.p5);
        let (mut rem, b) = if shift >= 0 {
            (self.num.shl(shift as usize), d_odd)
        } else {
            (self.num.clone(), d_odd.shl((-shift) as usize))
        };
        let max_bit = if is_subnormal {
            (e + 1074).max(0) as u32
        } else {
            52u32
        };
        let mut q = 0u64;
        let mut shifted_b = b.shl(max_bit as usize);
        for bit in (0..=max_bit).rev() {
            if rem.cmp_val(&shifted_b) != core::cmp::Ordering::Less {
                rem.sub_assign(&shifted_b);
                q |= 1u64 << bit;
            }
            if bit > 0 {
                shifted_b.shr1_assign();
            }
        }
        let round_up = match rem.shl(1).cmp_val(&b) {
            core::cmp::Ordering::Greater => true,
            core::cmp::Ordering::Less => false,
            core::cmp::Ordering::Equal => (q & 1) == 1,
        };
        if round_up {
            q += 1;
        }
        if is_subnormal {
            f64::from_bits(q)
        } else {
            if q == (1u64 << 53) {
                q >>= 1;
                e += 1;
                if e > 1023 {
                    return f64::INFINITY;
                }
            }
            let biased_exp = (e + 1023) as u64;
            f64::from_bits((biased_exp << 52) | (q & ((1u64 << 52) - 1)))
        }
    }

    fn floor_rem_u128(&self, max_e: i64) -> Option<(u128, BigUint, BigUint)> {
        if self.is_zero() {
            return Some((0, BigUint::zero(), BigUint::from_u64(1)));
        }
        let e = self.floor_log2()?;
        if e < 0 {
            let den = BigUint::pow5(self.p5).shl(self.p2 as usize);
            return Some((0, self.num.clone(), den));
        }
        if e > max_e || max_e > 125 {
            return None;
        }
        let den = BigUint::pow5(self.p5).shl(self.p2 as usize);
        let mut rem = self.num.clone();
        let mut q = 0u128;
        let max_bit = e as u32;
        let mut shifted_b = den.shl(max_bit as usize);
        for bit in (0..=max_bit).rev() {
            if rem.cmp_val(&shifted_b) != core::cmp::Ordering::Less {
                rem.sub_assign(&shifted_b);
                q |= 1u128 << bit;
            }
            if bit > 0 {
                shifted_b.shr1_assign();
            }
        }
        Some((q, rem, den))
    }
}

struct AtpLedger {
    init: DecDyadic,
    rem: DecDyadic,
    initial_atp_cap: f64,
    any_spent: bool,
}

impl AtpLedger {
    fn new(exact_atp_uj: Option<i64>, host_atp: f64) -> Self {
        match exact_atp_uj {
            Some(u) => {
                let init = DecDyadic::from_u64(u.max(0) as u64);
                Self {
                    rem: init.clone(),
                    init,
                    initial_atp_cap: f64::INFINITY,
                    any_spent: false,
                }
            }
            None => {
                let cap = if host_atp.is_finite() {
                    host_atp.max(0.0)
                } else {
                    0.0
                };
                let init = DecDyadic::from_f64_atp_uj(host_atp);
                Self {
                    rem: init.clone(),
                    init,
                    initial_atp_cap: cap,
                    any_spent: false,
                }
            }
        }
    }

    #[inline]
    fn rem_uj_f64(&self) -> f64 {
        self.rem.to_f64_rne().max(0.0)
    }

    #[inline]
    fn rem_atp_f64(&self) -> f64 {
        self.rem
            .div_1000()
            .to_f64_rne()
            .max(0.0)
            .min(self.initial_atp_cap)
    }

    fn rem_floor_div_250_i64(&self) -> i64 {
        let Some(e) = self.rem.floor_log2() else {
            return 0;
        };
        if e < 0 {
            return 0;
        }
        if e >= 72 {
            return i64::MAX;
        }
        let Some((q, _, _)) = self.rem.floor_rem_u128(71) else {
            return i64::MAX;
        };
        (q / 250).min(i64::MAX as u128) as i64
    }

    #[inline]
    fn write_host_atp(&self, host_atp: &mut f64) {
        if !self.any_spent {
            return;
        }
        *host_atp = self.rem_atp_f64();
    }

    fn debit(&mut self, amount: &DecDyadic) -> DecDyadic {
        if amount.is_zero() || self.rem.is_zero() {
            return DecDyadic::zero();
        }
        self.any_spent = true;
        if self.rem.cmp_val(amount) != core::cmp::Ordering::Greater {
            return core::mem::replace(&mut self.rem, DecDyadic::zero());
        }
        self.rem = self.rem.saturating_sub(amount);
        amount.clone()
    }

    fn debit_primary_immunity(&mut self, age_ticks: u32, load_umol: i64, inv_f32: f32) -> DecDyadic {
        let age_u = u64::from(age_ticks.min(30));
        let load_u = u64::try_from(load_umol.max(1)).unwrap_or(1);
        let clamped = self.rem.min_u64(5000);
        let req = clamped
            .mul(&DecDyadic::from_f32_nonneg(inv_f32))
            .mul_u64(age_u)
            .mul_u64(load_u)
            .div_pow2_pow5(5, 4); // 20_000 = 2^5 * 5^4
        self.debit(&req)
    }

    fn debit_clonal_load(&mut self, mem_eff: f64, load_umol: i64, inv_f32: f32) -> DecDyadic {
        let load_u = u64::try_from(load_umol.max(1)).unwrap_or(1);
        let clamped = self.rem.min_u64(5000);
        let inv_r = DecDyadic::from_f32_nonneg(inv_f32);
        let two_plus_3inv = DecDyadic::from_u64(2).add(&inv_r.mul_u64(3));
        let req = clamped
            .mul(&DecDyadic::from_f64_nonneg(mem_eff))
            .mul(&two_plus_3inv)
            .mul_u64(119)
            .mul_u64(load_u)
            .div_pow2_pow5(3, 5); // 25_000 = 2^3 * 5^5
        self.debit(&req)
    }

    fn final_spent_uj(&self) -> i64 {
        let spent = self.init.saturating_sub(&self.rem);
        let Some(e) = spent.floor_log2() else {
            return 0;
        };
        if e >= 63 {
            return i64::MAX;
        }
        if e < -1 {
            return 0;
        }
        if e == -1 {
            return if self.init.cmp_val(&DecDyadic::from_u64(1)) != core::cmp::Ordering::Less {
                1
            } else {
                0
            };
        }
        let Some((q, rem, den)) = spent.floor_rem_u128(62) else {
            return i64::MAX;
        };
        let carry = if self.init.cmp_val(&DecDyadic::from_u128(q + 1))
            != core::cmp::Ordering::Less
            && rem.shl(1).cmp_val(&den) != core::cmp::Ordering::Less
        {
            1u128
        } else {
            0u128
        };
        q.saturating_add(carry).min(i64::MAX as u128) as i64
    }
}

/// An intracellular mobile-element infection carried by a host organism.
///
/// `load_umol` is strictly accounted inside `Pool::Particles` (`Species::Organic`),
/// keeping host tissue (`Pool::Living`) and replicator particles (`Pool::Particles`)
/// as exact, non-overlapping `i64` ledger partitions.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActiveInfection {
    pub strain_id: u32,
    pub load_umol: i64,
    pub latent: bool,
    pub age_ticks: u32,
}

/// Per-host pathogen, adaptive pattern-memory, and commensal microbiome state.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct HostPathoState {
    pub infections: [Option<ActiveInfection>; MAX_HOST_INFECTIONS],
    pub memory: [u64; MEMORY_SLOTS],
    pub memory_strength: [f32; MEMORY_SLOTS],
    pub microbiome: [(u16, i64); MICROBIOME_SLOTS],
    pub immune_investment: f32,
    pub immune_enabled: bool,
    pub payload_enabled: bool,
    pub total_transductions: u64,
    pub clearance_events: u64,
    /// Exact 1-bit remainder (`0` or `1`) carried across clearances so 50% host salvage
    /// (`cleared / 2`) does not systematically round down chronic 1-umol clearances to 0%.
    #[serde(default)]
    pub clearance_salvage_rem: u8,
}

impl Default for HostPathoState {
    fn default() -> Self {
        Self {
            infections: [None; MAX_HOST_INFECTIONS],
            memory: [0u64; MEMORY_SLOTS],
            memory_strength: [0.0f32; MEMORY_SLOTS],
            microbiome: [(0u16, 0i64); MICROBIOME_SLOTS],
            immune_investment: 0.5,
            immune_enabled: true,
            payload_enabled: true,
            total_transductions: 0,
            clearance_events: 0,
            clearance_salvage_rem: 0,
        }
    }
}

impl HostPathoState {
    /// Creates a new uninfected host state with explicit global ablation flags.
    pub fn new(immune_investment: f32, immune_enabled: bool, payload_enabled: bool) -> Self {
        Self {
            immune_investment: immune_investment.clamp(0.0, 1.0),
            immune_enabled,
            payload_enabled,
            ..Self::default()
        }
    }

    /// Exact `i128` intracellular replicator load (`Pool::Particles`) across all infection slots.
    #[inline]
    pub fn intracellular_mass_i128(&self) -> i128 {
        self.infections
            .iter()
            .filter_map(|opt| opt.as_ref().map(|inf| i128::from(inf.load_umol)))
            .sum()
    }

    /// Total intracellular replicator load (`Pool::Particles`) across all infection slots.
    #[inline]
    pub fn intracellular_mass(&self) -> i64 {
        self.intracellular_mass_i128()
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }

    /// Exact `i128` commensal microbiome mass (`Pool::Particles`) across all 4 guild slots.
    #[inline]
    pub fn microbiome_mass_i128(&self) -> i128 {
        self.microbiome.iter().map(|&(_, m)| i128::from(m)).sum()
    }

    /// Total commensal microbiome mass (`Pool::Particles`) across all 4 guild slots.
    #[inline]
    pub fn microbiome_mass(&self) -> i64 {
        self.microbiome_mass_i128()
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }

    /// Exact `i128` total `Pool::Particles` mass owned by this host (intracellular + microbiome).
    #[inline]
    pub fn total_particle_mass_i128(&self) -> i128 {
        self.intracellular_mass_i128() + self.microbiome_mass_i128()
    }

    /// Total `Pool::Particles` mass owned by this host (intracellular + microbiome).
    #[inline]
    pub fn total_particle_mass(&self) -> i64 {
        self.total_particle_mass_i128()
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }

    /// Number of active/latent infections currently present on this host.
    #[inline]
    pub fn active_infection_count(&self) -> usize {
        self.infections.iter().filter(|o| o.is_some()).count()
    }

    /// Returns `true` if the host carries at least one infection (active or latent).
    #[inline]
    pub fn is_infected(&self) -> bool {
        self.infections.iter().any(|o| o.is_some())
    }

    /// Returns `true` if the host has any non-zero adaptive memory strength.
    #[inline]
    pub fn has_any_memory(&self) -> bool {
        self.memory_strength.iter().any(|&s| s > 0.0)
    }

    /// Returns `true` if the host already harbors `strain_id`.
    #[inline]
    pub fn has_strain(&self, strain_id: u32) -> bool {
        self.infections
            .iter()
            .any(|o| matches!(o, Some(inf) if inf.strain_id == strain_id))
    }

    /// Competitive exclusion multiplier in `(0.0, 1.0]` conferred by commensal microbiome.
    #[inline]
    pub fn competitive_shield(&self) -> f64 {
        let m = self.microbiome_mass().max(0) as f64;
        1.0 / (1.0 + 0.025 * m)
    }

    /// Digestive / nutrient-extraction bonus in `[0.0, 0.35]` conferred by commensal microbiome.
    #[inline]
    pub fn microbiome_digestive_bonus(&self) -> f64 {
        let m = self.microbiome_mass().max(0) as f64;
        if m <= 0.0 {
            0.0
        } else {
            0.35 * (m / (m + 40.0))
        }
    }

    /// Finds the highest-affinity active memory slot with `memory_affinity > 0.5`.
    /// Returns `Some((slot_index, affinity * strength))`.
    pub fn best_memory_match(&self, strain_key: u64) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for s in 0..MEMORY_SLOTS {
            let strength = self.memory_strength[s];
            if strength <= 0.0 {
                continue;
            }
            let aff = memory_affinity(self.memory[s], strain_key);
            if aff > 0.5 {
                let eff = aff * (strength as f64);
                if best.map_or(true, |(_, cur)| eff > cur) {
                    best = Some((s, eff));
                }
            }
        }
        best
    }

    /// Imprints a noisy complement of `strain_key` into one of the 8 adaptive memory slots.
    pub fn imprint_memory(&mut self, seed: u64, tick: u64, host_id: u64, strain_key: u64) {
        // Somatic hypermutation noise: 0 bits (65%) or 1 bit (35%), keeping affinity >= 0.95.
        let base_key = !strain_key;
        let u_noise = draw_f64(seed, tick, host_id, 0x4E01);
        let slot_key = if u_noise < 0.35 {
            flip_k_bits(base_key, 1, seed, tick, host_id, 0x4E02)
        } else {
            base_key
        };

        // 1. Reinforce an already closely-matching slot if present.
        for s in 0..MEMORY_SLOTS {
            if self.memory_strength[s] > 0.0 && memory_affinity(self.memory[s], strain_key) > 0.75 {
                self.memory[s] = slot_key;
                self.memory_strength[s] = 1.0;
                return;
            }
        }
        // 2. Otherwise fill the first unoccupied slot.
        for s in 0..MEMORY_SLOTS {
            if self.memory_strength[s] <= 0.0 {
                self.memory[s] = slot_key;
                self.memory_strength[s] = 1.0;
                return;
            }
        }
        // 3. Otherwise overwrite the weakest memory slot (deterministic lowest-index tie-break).
        let mut min_idx = 0usize;
        for s in 1..MEMORY_SLOTS {
            if self.memory_strength[s] < self.memory_strength[min_idx] {
                min_idx = s;
            }
        }
        self.memory[min_idx] = slot_key;
        self.memory_strength[min_idx] = 1.0;
    }

    /// Adds `mass_umol` of commensal symbiont guild `guild_id` (caller handles ledger transfer).
    pub fn add_microbiome_mass(&mut self, guild_id: u16, mass_umol: i64) -> Result<(), &'static str> {
        if guild_id == 0 || mass_umol < 0 {
            return Err("invalid microbiome guild or mass");
        }
        for &(g, m) in &self.microbiome {
            if m < 0 || (g == 0) != (m == 0) {
                return Err("corrupt microbiome slot");
            }
        }
        if mass_umol == 0 {
            return Ok(());
        }
        for slot in &mut self.microbiome {
            if slot.0 == guild_id {
                slot.1 = slot.1.checked_add(mass_umol).ok_or("microbiome overflow")?;
                return Ok(());
            }
        }
        for slot in &mut self.microbiome {
            if slot.0 == 0 && slot.1 == 0 {
                *slot = (guild_id, mass_umol);
                return Ok(());
            }
        }
        Err("host microbiome slots full")
    }
}

/// Mutable view of a host organism passed from `sim-life` / `sim-world` into `sim-patho`.
pub struct HostContext<'a> {
    pub host_id: u64,
    pub cell: usize,
    pub genome: &'a mut Genome,
    /// Host organic tissue mass in micromols (`Pool::Living`, `Species::Organic`).
    pub biomass: &'a mut i64,
    /// Structural host organic biomass floor (`NODE_MASS * max(nodes, 1)`).
    pub min_structural_biomass: i64,
    /// Host ATP energy reserve (debited by viral hijacking, immune expansion, and autoimmunity).
    pub atp: &'a mut f64,
    /// Host physiological stress in `[0.0, 1.0]` (starvation, hypoxia, thermal).
    pub stress: f32,
    /// Local cell UV transmittance in `[0.0, 1.0]`.
    pub uv_transmittance: f32,
}

/// Per-tick biological outcomes returned to `sim-world` / `sim-life` after stepping a host.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostStepOutcome {
    pub hijacked_umol: i64,
    pub shed_umol: i64,
    pub cleared_umol: i64,
    pub autoimmune_loss_umol: i64,
    pub rupture_loss_umol: i64,
    pub salvaged_umol: i64,
    pub detritus_delta: i64,
    /// Host-derived non-overflow detritus (`autoimmune`, `rupture`, `clearance_debris`, `microbiome`, missing-strain cleanup)
    /// routed spatially at the host's 3D position by `sim-world`.
    pub host_detritus_umol: i64,
    /// Extracellular `ParticleField` slot-8 eviction overflow routed at cell resolution.
    pub field_overflow_umol: i64,
    pub atp_cost: f64,
    pub replication_atp_cost: f64,
    pub immune_atp_cost: f64,
    pub atp_cost_uj: i64,
    pub replication_atp_cost_uj: i64,
    pub immune_atp_cost_uj: i64,
    pub lysis_damage: f64,
    pub autoimmune_damage: f64,
    pub new_infections: u32,
    pub latent_excisions: u32,
    pub bursts: u32,
    pub clearances: u32,
    pub transductions: u32,
    pub lethal_cause: Option<DeathCause>,
    pub microbiome_digestive_bonus: f64,
    pub catalytic_efficiencies: [f64; 3],
}

#[inline]
fn debit_host_biomass(
    biomass: &mut i64,
    autotrophic_stock: &mut Option<&mut f64>,
    loss: i64,
) {
    if loss <= 0 {
        return;
    }
    let old = *biomass;
    *biomass = old - loss;
    if let Some(stock) = autotrophic_stock.as_deref_mut() {
        if old > 0 {
            let frac = (loss as f64 / old as f64).clamp(0.0, 1.0);
            *stock = (*stock * (1.0 - frac)).clamp(0.0, (*biomass).max(0) as f64);
        } else {
            *stock = 0.0;
        }
    }
}

/// Splices any carried `GeneLocus` cargo from a mobile element into `genome.loci`.
/// Keeps `genome.loci` bounded to `<= 16` loci and deterministically sorted by `innovation`.
/// Returns the number of newly spliced/modified loci.
pub fn splice_cargo_into_genome(genome: &mut Genome, cargo: &[Option<GeneLocus>; 2]) -> u32 {
    let mut spliced = 0u32;
    for locus in cargo.iter().flatten() {
        if let Some(existing) = genome
            .loci
            .iter_mut()
            .find(|l| l.innovation == locus.innovation)
        {
            if existing.weights != locus.weights {
                existing.weights = locus.weights;
                spliced += 1;
            }
            continue;
        }
        if genome.loci.len() < 16 {
            genome.loci.push(locus.clone());
            spliced += 1;
        } else if let Some((rep_idx, _)) = genome.loci.iter().enumerate().min_by_key(|(_, l)| {
            let energy: i64 = l.weights.iter().map(|&w| i64::from(w).abs()).sum();
            (energy, l.innovation)
        }) {
            genome.loci[rep_idx] = locus.clone();
            spliced += 1;
        }
    }
    if spliced > 0 {
        genome.loci.sort_by_key(|l| l.innovation);
    }
    spliced
}

/// Evaluates a normalized 8-dimensional expressed phenotype vector directly from `genome.loci`.
/// Changes causally whenever horizontal gene transduction splices a new `GeneLocus`.
pub fn expressed_trait_vector(genome: &Genome) -> [f64; 8] {
    let mut acc = [0.0f64; 8];
    for locus in &genome.loci {
        for (dst, &w) in acc.iter_mut().zip(&locus.weights) {
            *dst += f64::from(w) / 16_384.0;
        }
    }
    for v in &mut acc {
        *v = libm::tanh(*v);
    }
    acc
}

/// Steps one host through exposure, latency excision, hijacking, adaptive immune clearance,
/// autoimmunity, chronic shedding, burst/lysis, and horizontal transduction.
///
/// Maintains strict `i64` partition conservation between `Pool::Living` (`host.biomass`)
/// and `Pool::Particles` (`field.total_mass + host_state.total_particle_mass()`).
#[allow(clippy::too_many_arguments)]
pub fn step_host_state(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
) -> Result<HostStepOutcome, &'static str> {
    step_host_state_with_source(
        seed,
        tick,
        host_state,
        host,
        None,
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
    )
}

/// Source-aware variant of [`step_host_state`] that proportionally scales and bounds
/// optional `autotrophic_stock` across autoimmune, viral hijack, rupture, and salvage debits,
/// and enforces strict ATP affordability on viral hijacking.
#[allow(clippy::too_many_arguments)]
pub fn step_host_state_with_source(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    autotrophic_stock: Option<&mut f64>,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
) -> Result<HostStepOutcome, &'static str> {
    step_host_state_with_source_mode(
        seed,
        tick,
        host_state,
        host,
        autotrophic_stock,
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
        false,
    )
}

/// Paired-ablation variant of [`step_host_state_with_source`] allowing selection between
/// exact 1-bit remainder salvage (`legacy_truncating_salvage = false`, default) and
/// pre-D5 integer truncating salvage (`cleared / 2`).
#[allow(clippy::too_many_arguments)]
pub fn step_host_state_with_source_mode(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    autotrophic_stock: Option<&mut f64>,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
    legacy_truncating_salvage: bool,
) -> Result<HostStepOutcome, &'static str> {
    step_host_state_with_source_mode_opt(
        seed,
        tick,
        host_state,
        host,
        autotrophic_stock,
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
        legacy_truncating_salvage,
        true,
    )
}

/// Option-controlled variant of [`step_host_state_with_source_mode`], allowing callers
/// that ignore `catalytic_efficiencies` to skip computing it on every host.
#[allow(clippy::too_many_arguments)]
pub fn step_host_state_with_source_mode_opt(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    autotrophic_stock: Option<&mut f64>,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
    legacy_truncating_salvage: bool,
    compute_catalytic: bool,
) -> Result<HostStepOutcome, &'static str> {
    step_host_state_with_source_mode_opt_internal(
        seed,
        tick,
        host_state,
        host,
        autotrophic_stock,
        None,
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
        legacy_truncating_salvage,
        compute_catalytic,
        true,
    )
}

/// Exact-microjoule variant of [`step_host_state_with_source_mode_opt`] preserving sub-ULP
/// integer ATP accounting when the caller's stock is an `i64` microjoule balance near `2^60`.
#[allow(clippy::too_many_arguments)]
pub fn step_host_state_with_source_mode_opt_exact_uj(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    autotrophic_stock: Option<&mut f64>,
    exact_atp_uj: i64,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
    legacy_truncating_salvage: bool,
    compute_catalytic: bool,
) -> Result<HostStepOutcome, &'static str> {
    step_host_state_with_source_mode_opt_internal(
        seed,
        tick,
        host_state,
        host,
        autotrophic_stock,
        Some(exact_atp_uj),
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
        legacy_truncating_salvage,
        compute_catalytic,
        true,
    )
}

/// Exact-microjoule variant with explicit same-tick exposure gating so fast/slow host
/// partitioning never alters intra-tick exposure timing.
/// Bit-exact single-step IEEE-754 RNE value of `(20 * inv_clamped) / 1000 = inv_clamped / 50`,
/// matching `DecDyadic::from_f32_nonneg(inv_clamped).mul_u64(20).div_1000().to_f64_rne()`
/// bit-for-bit across all finite/non-finite `f32` inputs with zero heap allocation.
#[inline]
pub(crate) fn baseline_immune_atp_f64_rne(immune_investment: f32) -> f64 {
    let inv_f32 = if immune_investment.is_finite() {
        immune_investment.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if inv_f32 <= 0.0 {
        return 0.0;
    }
    let bits = inv_f32.to_bits();
    let raw_exp = (bits >> 23) & 0xFF;
    let frac = bits & ((1u32 << 23) - 1);
    let (mant, exp2) = if raw_exp == 0 {
        (u64::from(frac), -149i32)
    } else {
        (u64::from((1u32 << 23) | frac), (raw_exp as i32) - 150)
    };
    let bl = 64 - mant.leading_zeros();
    let sh = 24 - bl;
    let m_norm = mant << sh;
    let e_norm = exp2 - (sh as i32);
    let k: i32 = if m_norm >= (25u64 << 19) { 19 } else { 18 };
    let mut e = k + e_norm - 1;
    let num = m_norm << ((52 - k) as u32);
    let mut q = num / 25;
    let rem = num % 25;
    if rem >= 13 {
        q += 1;
    }
    if q == (1u64 << 53) {
        q >>= 1;
        e += 1;
    }
    let biased_exp = (e + 1023) as u64;
    f64::from_bits((biased_exp << 52) | (q & ((1u64 << 52) - 1)))
}

#[allow(clippy::too_many_arguments)]
pub fn step_host_state_with_source_mode_opt_exact_uj_with_exposure(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    autotrophic_stock: Option<&mut f64>,
    exact_atp_uj: i64,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
    legacy_truncating_salvage: bool,
    compute_catalytic: bool,
    allow_exposure: bool,
) -> Result<HostStepOutcome, &'static str> {
    step_host_state_with_source_mode_opt_internal(
        seed,
        tick,
        host_state,
        host,
        autotrophic_stock,
        Some(exact_atp_uj),
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
        legacy_truncating_salvage,
        compute_catalytic,
        allow_exposure,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_host_state_in_batch<A: StrainArenaAccess>(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    autotrophic_stock: Option<&mut f64>,
    exact_atp_uj: i64,
    arena: &mut A,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
    legacy_truncating_salvage: bool,
    compute_catalytic: bool,
    allow_exposure: bool,
) -> Result<HostStepOutcome, &'static str> {
    if host.cell >= field.num_cells() {
        return Err("host cell out of range");
    }
    step_host_state_inner(
        seed,
        tick,
        host_state,
        host,
        autotrophic_stock,
        Some(exact_atp_uj),
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
        legacy_truncating_salvage,
        compute_catalytic,
        allow_exposure,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn step_host_state_with_source_mode_opt_internal(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    mut autotrophic_stock: Option<&mut f64>,
    exact_atp_uj: Option<i64>,
    arena: &mut StrainArena,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
    legacy_truncating_salvage: bool,
    compute_catalytic: bool,
    allow_exposure: bool,
) -> Result<HostStepOutcome, &'static str> {
    if host.cell >= field.num_cells() {
        return Err("host cell out of range");
    }

    let cell_snap = field.cells[host.cell];
    let field_scalars = (
        field.total_mass,
        field.total_overflow_detritus,
        field.total_decayed_detritus,
        field.total_transported,
    );
    let host_state_snap = host_state.clone();
    let bio_snap = *host.biomass;
    let atp_snap = *host.atp;
    let auto_snap = autotrophic_stock.as_deref().copied();
    let ledger_snap = ledger.clone();
    let mut arena_snap: Option<StrainArena> = None;
    let mut genome_snap: Option<Genome> = None;

    match step_host_state_inner(
        seed,
        tick,
        host_state,
        host,
        autotrophic_stock.as_deref_mut(),
        exact_atp_uj,
        arena,
        field,
        ledger,
        global_immune_enabled,
        global_payload_enabled,
        legacy_truncating_salvage,
        compute_catalytic,
        allow_exposure,
        Some(&mut arena_snap),
        Some(&mut genome_snap),
    ) {
        Ok(outcome) => Ok(outcome),
        Err(e) => {
            field.cells[host.cell] = cell_snap;
            field.total_mass = field_scalars.0;
            field.total_overflow_detritus = field_scalars.1;
            field.total_decayed_detritus = field_scalars.2;
            field.total_transported = field_scalars.3;
            *host_state = host_state_snap;
            *host.biomass = bio_snap;
            *host.atp = atp_snap;
            if let (Some(dst), Some(v)) = (autotrophic_stock, auto_snap) {
                *dst = v;
            }
            if let Some(g) = genome_snap {
                *host.genome = g;
            }
            if let Some(a) = arena_snap {
                *arena = a;
            }
            *ledger = ledger_snap;
            Err(e)
        }
    }
}

/// Sigmoidal squared-Hill intracellular hijack demand coefficient (`<= 0.40`, half-saturation `h = 0.11`),
/// bounding diversion in small/nutrient-poor hosts while preserving rich-host completion bursts.
#[inline]
pub fn hijack_demand_coeff(h_rate: f64) -> f64 {
    let h = if h_rate.is_finite() {
        h_rate.clamp(0.0, 0.5)
    } else {
        0.0
    };
    let h2 = h * h;
    (0.40 * h2) / (h2 + 0.11 * 0.11)
}

#[allow(clippy::too_many_arguments)]
fn step_host_state_inner<A: StrainArenaAccess>(
    seed: u64,
    tick: u64,
    host_state: &mut HostPathoState,
    host: &mut HostContext<'_>,
    mut autotrophic_stock: Option<&mut f64>,
    exact_atp_uj: Option<i64>,
    arena: &mut A,
    field: &mut ParticleField,
    ledger: &mut Ledger,
    global_immune_enabled: bool,
    global_payload_enabled: bool,
    legacy_truncating_salvage: bool,
    compute_catalytic: bool,
    allow_exposure: bool,
    mut arena_snap: Option<&mut Option<StrainArena>>,
    mut genome_snap: Option<&mut Option<Genome>>,
) -> Result<HostStepOutcome, &'static str> {
    if host.cell >= field.num_cells() {
        return Err("host cell out of range");
    }

    let immune_on = global_immune_enabled && host_state.immune_enabled;
    let payload_on = global_payload_enabled && host_state.payload_enabled;
    let inv_f32 = if host_state.immune_investment.is_finite() {
        host_state.immune_investment.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let inv = f64::from(inv_f32);
    let structural_floor = host.min_structural_biomass.max(0);
    let hijack_floor = structural_floor.saturating_add(2).max(MIN_HOST_BIOMASS);
    let lethal_floor = structural_floor.max(LETHAL_BIOMASS_THRESHOLD);

    let mut outcome = HostStepOutcome {
        microbiome_digestive_bonus: if compute_catalytic {
            host_state.microbiome_digestive_bonus()
        } else {
            0.0
        },
        catalytic_efficiencies: if compute_catalytic {
            host_catalytic_efficiencies(&host.genome.surface_tags, &DEFAULT_CATALYTIC_OPTIMA)
        } else {
            [1.0; 3]
        },
        ..HostStepOutcome::default()
    };

    let mut atp_ledger = AtpLedger::new(exact_atp_uj, *host.atp);
    let mut immune_spent_dec = DecDyadic::zero();
    let mut rep_spent_dec = DecDyadic::zero();
    let mut rep_whole_uj = 0i128;

    // 1. Baseline immune maintenance + slow memory decay + autoimmunity check.
    if immune_on {
        let actual_base = atp_ledger.debit(&DecDyadic::from_f32_nonneg(inv_f32).mul_u64(20));
        immune_spent_dec = immune_spent_dec.add(&actual_base);
        atp_ledger.write_host_atp(host.atp);

        if host_state.has_any_memory() {
            for s in 0..MEMORY_SLOTS {
                let strength = host_state.memory_strength[s];
                if strength <= 0.0 {
                    continue;
                }
                if is_self_reactive(host_state.memory[s], host.genome.self_tag) {
                    let s_pos = if strength.is_finite() {
                        strength.max(0.0)
                    } else {
                        0.0
                    };
                    let dmg = 0.06 * f64::from(s_pos) * (0.5 + 0.5 * inv);
                    outcome.autoimmune_damage += dmg;
                    let s_r = DecDyadic::from_f32_nonneg(s_pos);
                    let inv_r = DecDyadic::from_f32_nonneg(inv_f32);
                    let auto_req = s_r.mul_u64(120).add(&s_r.mul(&inv_r).mul_u64(120));
                    let actual_auto = atp_ledger.debit(&auto_req);
                    immune_spent_dec = immune_spent_dec.add(&actual_auto);
                    atp_ledger.write_host_atp(host.atp);

                    if *host.biomass > 0 {
                        let raw_loss = libm::ceil((*host.biomass as f64) * dmg * 0.25) as i64;
                        let loss = raw_loss.max(1).min(*host.biomass);
                        if loss > 0 {
                            ledger.transfer(Pool::Living, Pool::Detritus, Species::Organic, loss)?;
                            debit_host_biomass(host.biomass, &mut autotrophic_stock, loss);
                            outcome.autoimmune_loss_umol = outcome
                                .autoimmune_loss_umol
                                .checked_add(loss)
                                .ok_or("host pathology mass counter overflow")?;
                            outcome.host_detritus_umol = outcome
                                .host_detritus_umol
                                .checked_add(loss)
                                .ok_or("host pathology mass counter overflow")?;
                            outcome.detritus_delta = outcome
                                .detritus_delta
                                .checked_add(loss)
                                .ok_or("host pathology mass counter overflow")?;
                        }
                    }
                    if (*host.biomass <= lethal_floor || outcome.autoimmune_damage >= 1.0)
                        && outcome.lethal_cause.is_none()
                    {
                        outcome.lethal_cause = Some(DeathCause::Autoimmune);
                    }
                }
                // Gentle memory decay (half-life ~13,860 ticks).
                let decayed = strength * 0.99995;
                if decayed < 0.01 {
                    host_state.memory[s] = 0;
                    host_state.memory_strength[s] = 0.0;
                } else {
                    host_state.memory_strength[s] = decayed;
                }
            }
        }
    }

    // 2. Exposure to extracellular free particles in host's local cell.
    if allow_exposure
        && field.cell_has_particles(host.cell)
        && host_state.active_infection_count() < MAX_HOST_INFECTIONS
    {
        let shield = host_state.competitive_shield();
        let local_slots = *field.cell_slots(host.cell);
        for slot in local_slots {
            if slot.strain_id == 0 || slot.mass_umol <= 0 {
                continue;
            }
            if host_state.active_infection_count() >= MAX_HOST_INFECTIONS {
                break;
            }
            if host_state.has_strain(slot.strain_id) {
                continue;
            }
            let Some(strain) = arena.get(slot.strain_id).cloned() else {
                continue;
            };
            let (target_idx, _k_bind) =
                best_binding_affinity(strain.key, &host.genome.surface_tags);
            let p_inf = infection_probability(
                strain.key,
                host.genome.surface_tags[target_idx],
                slot.mass_umol,
                shield,
            );
            let u_exp = draw_f64(
                seed,
                tick,
                host.host_id,
                0x1000u64.wrapping_add(u64::from(slot.strain_id)),
            );
            if u_exp < p_inf {
                let desired_entry = (slot.mass_umol / 8).clamp(1, 3);
                if let Some(snap) = arena_snap.as_deref_mut() {
                    if snap.is_none() {
                        *snap = Some(arena.snapshot_arena());
                    }
                }
                let entry_umol = field.withdraw_particles_with_access(
                    host.cell,
                    slot.strain_id,
                    desired_entry,
                    Some(arena),
                );
                if entry_umol > 0 {
                    let u_lat = draw_f64(
                        seed,
                        tick,
                        host.host_id,
                        0x1400u64.wrapping_add(u64::from(slot.strain_id)),
                    );
                    let latent = u_lat < (strain.latency_prob as f64).clamp(0.0, 1.0);
                    if let Some(empty_slot) = host_state.infections.iter_mut().find(|o| o.is_none())
                    {
                        *empty_slot = Some(ActiveInfection {
                            strain_id: slot.strain_id,
                            load_umol: entry_umol,
                            latent,
                            age_ticks: 0,
                        });
                        arena.access_inc_active_hosts(slot.strain_id);
                        outcome.new_infections += 1;

                        if payload_on
                            && (strain.cargo[0].is_some() || strain.cargo[1].is_some())
                            && draw_f64(
                                seed,
                                tick,
                                host.host_id,
                                0x1800u64.wrapping_add(u64::from(slot.strain_id)),
                            ) < P_SPLICE_ENTRY
                        {
                            if let Some(gsnap) = genome_snap.as_deref_mut() {
                                if gsnap.is_none() {
                                    *gsnap = Some(host.genome.clone());
                                }
                            }
                            let spliced = splice_cargo_into_genome(host.genome, &strain.cargo);
                            outcome.transductions += spliced;
                            host_state.total_transductions = host_state
                                .total_transductions
                                .checked_add(u64::from(spliced))
                                .ok_or("host transduction counter overflow")?;
                        }
                    } else {
                        // Should never happen due to count check, but return safely to field.
                        field.deposit_particles_with_access(
                            host.cell,
                            slot.strain_id,
                            entry_umol,
                            ledger,
                            Some(arena),
                        )?;
                    }
                }
            }
        }
    }

    // 3. Step all intracellular infections in two passes:
    //    Pass 1 (3a): missing-strain cleanup, stress-excision from latency, and age advance.
    //    3b: order-invariant, slot-split-invariant shared host biosynthesis allocation.
    //    Pass 2 (3c-3e): burst/lysis, innate + adaptive clearance, and chronic shedding.
    if host_state.is_infected() {
        let eff_stress = host.stress.max(host.uv_transmittance * 0.9);
        let mut active_strains: [Option<crate::strain::MobileStrain>; MAX_HOST_INFECTIONS] =
            [const { None }; MAX_HOST_INFECTIONS];
        let mut demand_slots: [(u32, usize, f64, i64); MAX_HOST_INFECTIONS] =
            [(0, 0, 0.0, 0); MAX_HOST_INFECTIONS];
        let mut demand_len = 0usize;

        for slot_idx in 0..MAX_HOST_INFECTIONS {
            let Some(mut inf) = host_state.infections[slot_idx] else {
                continue;
            };
            let Some(strain) = arena.get(inf.strain_id).cloned() else {
                // Defensive cleanup if strain was somehow missing.
                if inf.load_umol > 0 {
                    ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, inf.load_umol)?;
                    outcome.host_detritus_umol = outcome
                        .host_detritus_umol
                        .checked_add(inf.load_umol)
                        .ok_or("host pathology mass counter overflow")?;
                    outcome.detritus_delta = outcome
                        .detritus_delta
                        .checked_add(inf.load_umol)
                        .ok_or("host pathology mass counter overflow")?;
                }
                host_state.infections[slot_idx] = None;
                continue;
            };

            // 3a. Latency: strictly silent (0 hijack, 0 shed, 0 burst, hidden from innate ramp)
            // until host stress crosses `stress_excision_threshold`.
            if inf.latent {
                if eff_stress >= strain.stress_excision_threshold {
                    inf.latent = false;
                    inf.age_ticks = 0;
                    outcome.latent_excisions += 1;
                } else {
                    host_state.infections[slot_idx] = Some(inf);
                    continue;
                }
            }

            inf.age_ticks = inf.age_ticks.saturating_add(1);
            host_state.infections[slot_idx] = Some(inf);
            if inf.load_umol > 0 {
                let d_s =
                    (inf.load_umol as f64) * hijack_demand_coeff(f64::from(strain.hijack_rate));
                if d_s > 0.0 {
                    demand_slots[demand_len] = (inf.strain_id, slot_idx, d_s, inf.load_umol);
                    demand_len += 1;
                }
            }
            active_strains[slot_idx] = Some(strain);
        }

        // 3b. Order-invariant, slot-split-invariant shared host biosynthesis allocation (`Pool::Living` -> `Pool::Particles`).
        if demand_len > 0 {
            let avail_0 = (*host.biomass - hijack_floor).max(0);
            let atp_cap_0 = atp_ledger.rem_floor_div_250_i64();
            if avail_0 > 0 && atp_cap_0 > 0 {
                let d_slice = &mut demand_slots[..demand_len];
                d_slice.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let mut l_tot = 0.0f64;
                let mut d_tot = 0.0f64;
                for &(_, _, d_s, ld) in d_slice.iter() {
                    l_tot += ld as f64;
                    d_tot += d_s;
                }
                if d_tot > 0.0 {
                    let atp_factor_0 =
                        0.6 + 0.4 * ((atp_ledger.rem_atp_f64() / 10.0).clamp(0.0, 1.0));
                    let host_sat = (avail_0 as f64) / ((avail_0 as f64) + 0.65 * l_tot);
                    let raw_tot = d_tot * host_sat * atp_factor_0;
                    let u_tot = draw_f64(seed, tick, host.host_id, 0x2000u64);
                    let cap_tot = avail_0.min(atp_cap_0);
                    let alloc_tot = stoch_round(raw_tot, u_tot).min(cap_tot);
                    if alloc_tot > 0 {
                        let mut alloc_by_slot = [0i64; MAX_HOST_INFECTIONS];
                        if demand_len == 1 {
                            alloc_by_slot[d_slice[0].1] = alloc_tot;
                        } else {
                            let alloc_u = u128::from(alloc_tot as u64);
                            let scale_w = (1u64 << 52) as f64;
                            let mut weights = [1u128; MAX_HOST_INFECTIONS];
                            let mut w_sum = 0u128;
                            for (idx_d, &(_, _, d_s, _)) in d_slice.iter().enumerate() {
                                let w_k = libm::round((d_s / d_tot) * scale_w).max(1.0) as u128;
                                weights[idx_d] = w_k;
                                w_sum += w_k;
                            }
                            let mut rem_list = [(0u128, 0u64, 0u32, 0usize); MAX_HOST_INFECTIONS];
                            let mut sum_floor = 0i64;
                            for (idx_d, &(sid, sidx, _, _)) in d_slice.iter().enumerate() {
                                let num = alloc_u * weights[idx_d];
                                let fl = (num / w_sum) as i64;
                                let rem = num % w_sum;
                                let tie = draw(seed, tick, host.host_id, 0x2400u64 ^ u64::from(sid));
                                alloc_by_slot[sidx] = fl;
                                sum_floor += fl;
                                rem_list[idx_d] = (rem, tie, sid, sidx);
                            }
                            rem_list[..demand_len].sort_unstable_by(|a, b| {
                                b.0.cmp(&a.0)
                                    .then_with(|| b.1.cmp(&a.1))
                                    .then_with(|| b.2.cmp(&a.2))
                                    .then_with(|| b.3.cmp(&a.3))
                            });
                            let mut rem_units = alloc_tot - sum_floor;
                            let mut r_idx = 0usize;
                            while rem_units > 0 && r_idx < demand_len {
                                let sidx = rem_list[r_idx].3;
                                alloc_by_slot[sidx] += 1;
                                rem_units -= 1;
                                r_idx += 1;
                            }
                            debug_assert_eq!(alloc_by_slot.iter().sum::<i64>(), alloc_tot);
                        }
                        for &(_, sidx, _, _) in d_slice.iter() {
                            let hijack = alloc_by_slot[sidx];
                            if hijack > 0 {
                                let mut inf = host_state.infections[sidx]
                                    .expect("active infection must exist in slot");
                                ledger.transfer(
                                    Pool::Living,
                                    Pool::Particles,
                                    Species::Organic,
                                    hijack,
                                )?;
                                debit_host_biomass(host.biomass, &mut autotrophic_stock, hijack);
                                inf.load_umol = inf
                                    .load_umol
                                    .checked_add(hijack)
                                    .ok_or("host pathology mass counter overflow")?;
                                host_state.infections[sidx] = Some(inf);
                                outcome.hijacked_umol = outcome
                                    .hijacked_umol
                                    .checked_add(hijack)
                                    .ok_or("host pathology mass counter overflow")?;

                                let rep_uj = u128::from(hijack as u64) * 250;
                                let actual_rep = atp_ledger.debit(&DecDyadic::from_u128(rep_uj));
                                rep_spent_dec = rep_spent_dec.add(&actual_rep);
                                rep_whole_uj += i128::try_from(rep_uj).unwrap_or(i128::MAX);
                                atp_ledger.write_host_atp(host.atp);
                            }
                        }
                    }
                }
            }
        }

        for slot_idx in 0..MAX_HOST_INFECTIONS {
            let Some(strain) = active_strains[slot_idx].take() else {
                continue;
            };
            let Some(mut inf) = host_state.infections[slot_idx] else {
                continue;
            };

            // 3c. Burst / Tissue Lysis when intracellular load reaches `burst_threshold`.
            if inf.load_umol >= strain.burst_threshold.max(1) {
                if let Some(snap) = arena_snap.as_deref_mut() {
                    if snap.is_none() {
                        *snap = Some(arena.snapshot_arena());
                    }
                }
                let burst_umol = inf.load_umol;
                let prev_mut_ref = arena.arena().mutation_capacity_refusals;
                let daughter_id = arena.access_mutate_daughter(
                    seed,
                    tick,
                    host.host_id,
                    inf.strain_id,
                    host.genome,
                    payload_on,
                    DEFAULT_PACKAGE_PROB,
                    0x3000u64.wrapping_add((slot_idx as u64) * 512),
                )?;
                if arena.arena().mutation_capacity_refusals > prev_mut_ref && burst_umol >= 4 {
                    let refused_share = ((i128::from(burst_umol) * 3) / 10).max(1) as u64;
                    arena.access_record_refused_mass(refused_share);
                }
                if daughter_id != inf.strain_id && burst_umol >= 4 {
                    let mut_share = ((i128::from(burst_umol) * 3) / 10).max(1) as i64;
                    let parent_share = burst_umol - mut_share;
                    let ov_p = field.deposit_particles_with_access(
                        host.cell,
                        inf.strain_id,
                        parent_share,
                        ledger,
                        Some(arena),
                    )?;
                    let ov_d = field.deposit_particles_with_access(
                        host.cell,
                        daughter_id,
                        mut_share,
                        ledger,
                        Some(arena),
                    )?;
                    let ov_sum = ov_p
                        .checked_add(ov_d)
                        .ok_or("overflow detritus sum overflow")?;
                    outcome.field_overflow_umol = outcome
                        .field_overflow_umol
                        .checked_add(ov_sum)
                        .ok_or("overflow detritus sum overflow")?;
                    outcome.detritus_delta = outcome
                        .detritus_delta
                        .checked_add(ov_sum)
                        .ok_or("detritus delta sum overflow")?;
                } else {
                    let ov = field.deposit_particles_with_access(
                        host.cell,
                        inf.strain_id,
                        burst_umol,
                        ledger,
                        Some(arena),
                    )?;
                    outcome.field_overflow_umol = outcome
                        .field_overflow_umol
                        .checked_add(ov)
                        .ok_or("overflow detritus sum overflow")?;
                    outcome.detritus_delta = outcome
                        .detritus_delta
                        .checked_add(ov)
                        .ok_or("detritus delta sum overflow")?;
                }
                outcome.shed_umol = outcome
                    .shed_umol
                    .checked_add(burst_umol)
                    .ok_or("host pathology mass counter overflow")?;
                outcome.bursts += 1;

                let dmg = ((burst_umol as f64)
                    / ((*host.biomass as f64) + (burst_umol as f64)).max(1.0))
                .clamp(0.15, 0.85);
                outcome.lysis_damage += dmg;

                if *host.biomass > 0 {
                    let rupture_loss = (burst_umol / 4).max(1).min(*host.biomass);
                    ledger.transfer(Pool::Living, Pool::Detritus, Species::Organic, rupture_loss)?;
                    debit_host_biomass(host.biomass, &mut autotrophic_stock, rupture_loss);
                    outcome.rupture_loss_umol = outcome
                        .rupture_loss_umol
                        .checked_add(rupture_loss)
                        .ok_or("host pathology mass counter overflow")?;
                    outcome.host_detritus_umol = outcome
                        .host_detritus_umol
                        .checked_add(rupture_loss)
                        .ok_or("host pathology mass counter overflow")?;
                    outcome.detritus_delta = outcome
                        .detritus_delta
                        .checked_add(rupture_loss)
                        .ok_or("host pathology mass counter overflow")?;
                }
                if *host.biomass <= lethal_floor || outcome.lysis_damage >= 0.75 {
                    if outcome.lethal_cause.is_none() {
                        outcome.lethal_cause = Some(DeathCause::ViralLysis);
                    }
                } else if immune_on && outcome.lethal_cause.is_none() {
                    host_state.imprint_memory(seed, tick, host.host_id, strain.key);
                }

                arena.access_dec_active_hosts(inf.strain_id);
                host_state.infections[slot_idx] = None;
                continue;
            }

            // 3d. Innate + Adaptive Immune Clearance (`Pool::Particles` -> `Living` salvage + `Detritus`).
            let innate_ramp = ((inf.age_ticks as f64) / 28.0).min(1.0);
            let innate_rate = 0.012 + 0.048 * innate_ramp;
            let innate_floor = 0.050 * innate_ramp;

            let mut adaptive_rate = 0.0f64;
            let mut adaptive_floor = 0.0f64;
            let rem_uj_3d = atp_ledger.rem_uj_f64();
            if immune_on && rem_uj_3d > 0.0 {
                let rem_uj_clamped = rem_uj_3d.clamp(0.0, 5000.0);
                let atp_avail = rem_uj_clamped / 5000.0;
                if let Some((mem_idx, mem_eff)) = host_state.best_memory_match(strain.key) {
                    // Immediate anamnestic clonal recall (>= 2.5x faster clearance than naive 1st exposure).
                    let mem_rate = (0.34 * mem_eff * (0.4 + 0.6 * inv)) * atp_avail;
                    adaptive_rate = mem_rate;
                    adaptive_floor = 0.65 * mem_rate;
                    // Clonal expansion reinforces memory strength and debits real ATP.
                    host_state.memory_strength[mem_idx] =
                        (host_state.memory_strength[mem_idx] + 0.08).min(1.0);
                    let actual_load =
                        atp_ledger.debit_clonal_load(mem_eff, inf.load_umol, inv_f32);
                    let actual_base =
                        atp_ledger.debit(&DecDyadic::from_f32_nonneg(inv_f32).mul_u64(450));
                    immune_spent_dec = immune_spent_dec.add(&actual_load).add(&actual_base);
                    atp_ledger.write_host_atp(host.atp);
                } else {
                    // Slow naive primary adaptive induction.
                    let age_c = (inf.age_ticks.min(30)) as f64;
                    let primary_ramp = age_c / 30.0;
                    let prim_rate = 0.03 * primary_ramp * inv * atp_avail;
                    adaptive_rate = prim_rate;
                    adaptive_floor = 0.03 * primary_ramp * inv;
                    let actual_prim =
                        atp_ledger.debit_primary_immunity(inf.age_ticks, inf.load_umol, inv_f32);
                    immune_spent_dec = immune_spent_dec.add(&actual_prim);
                    atp_ledger.write_host_atp(host.atp);
                }
            }

            let clear_f = (inf.load_umol as f64) * (innate_rate + adaptive_rate)
                + innate_floor
                + adaptive_floor;
            let u_clr = draw_f64(
                seed,
                tick,
                host.host_id,
                0x2800u64.wrapping_add((slot_idx as u64) * 19),
            );
            let cleared = stoch_round(clear_f, u_clr).min(inf.load_umol);
            if cleared > 0 {
                inf.load_umol -= cleared;
                outcome.cleared_umol = outcome
                    .cleared_umol
                    .checked_add(cleared)
                    .ok_or("host pathology mass counter overflow")?;
                // Salvage 50% back into host biomass (`Living`), release 50% debris to `Detritus`,
                // carrying one parity remainder bit per host so repeated 1-umol clearances yield exact 50%.
                let (recycle, debris) = if legacy_truncating_salvage {
                    let r = cleared / 2;
                    (r, cleared - r)
                } else {
                    let rem = i64::from(host_state.clearance_salvage_rem & 1);
                    let r = (cleared / 2) + ((cleared & 1) & rem);
                    host_state.clearance_salvage_rem = ((cleared & 1) ^ rem) as u8;
                    (r, cleared - r)
                };
                if recycle > 0 {
                    ledger.transfer(Pool::Particles, Pool::Living, Species::Organic, recycle)?;
                    *host.biomass = host
                        .biomass
                        .checked_add(recycle)
                        .ok_or("host pathology mass counter overflow")?;
                    outcome.salvaged_umol = outcome
                        .salvaged_umol
                        .checked_add(recycle)
                        .ok_or("host pathology mass counter overflow")?;
                    if let Some(stock) = autotrophic_stock.as_deref_mut() {
                        *stock = stock.clamp(0.0, (*host.biomass).max(0) as f64);
                    }
                }
                if debris > 0 {
                    ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, debris)?;
                    outcome.host_detritus_umol = outcome
                        .host_detritus_umol
                        .checked_add(debris)
                        .ok_or("host pathology mass counter overflow")?;
                    outcome.detritus_delta = outcome
                        .detritus_delta
                        .checked_add(debris)
                        .ok_or("host pathology mass counter overflow")?;
                }
            }

            if inf.load_umol == 0 {
                if immune_on {
                    host_state.imprint_memory(seed, tick, host.host_id, strain.key);
                }
                if payload_on
                    && (strain.cargo[0].is_some() || strain.cargo[1].is_some())
                    && draw_f64(
                        seed,
                        tick,
                        host.host_id,
                        0x2C00u64.wrapping_add((slot_idx as u64) * 23),
                    ) < P_SPLICE_CLEAR
                {
                    if let Some(gsnap) = genome_snap.as_deref_mut() {
                        if gsnap.is_none() {
                            *gsnap = Some(host.genome.clone());
                        }
                    }
                    let spliced = splice_cargo_into_genome(host.genome, &strain.cargo);
                    outcome.transductions += spliced;
                    host_state.total_transductions = host_state
                        .total_transductions
                        .checked_add(u64::from(spliced))
                        .ok_or("host transduction counter overflow")?;
                }
                host_state.clearance_events = host_state
                    .clearance_events
                    .checked_add(1)
                    .ok_or("host clearance counter overflow")?;
                outcome.clearances += 1;
                if let Some(snap) = arena_snap.as_deref_mut() {
                    if snap.is_none() {
                        *snap = Some(arena.snapshot_arena());
                    }
                }
                arena.access_dec_active_hosts(inf.strain_id);
                host_state.infections[slot_idx] = None;
                continue;
            }

            // 3e. Chronic shedding into local cell `ParticleField` (`Pool::Particles` conserved).
            if inf.load_umol >= 3 {
                let shed_f = 0.030 * (inf.load_umol as f64);
                let u_shed = draw_f64(
                    seed,
                    tick,
                    host.host_id,
                    0x3800u64.wrapping_add((slot_idx as u64) * 29),
                );
                let shed = stoch_round(shed_f, u_shed).min(inf.load_umol - 1);
                if shed > 0 {
                    if let Some(snap) = arena_snap.as_deref_mut() {
                        if snap.is_none() {
                            *snap = Some(arena.snapshot_arena());
                        }
                    }
                    let u_mut = draw_f64(
                        seed,
                        tick,
                        host.host_id,
                        0x3C00u64.wrapping_add((slot_idx as u64) * 31),
                    );
                    let out_strain_id = if u_mut < 0.25 {
                        let prev_mut_ref = arena.arena().mutation_capacity_refusals;
                        let daughter_id = arena.access_mutate_daughter(
                            seed,
                            tick,
                            host.host_id,
                            inf.strain_id,
                            host.genome,
                            payload_on,
                            DEFAULT_PACKAGE_PROB,
                            0x4000u64.wrapping_add((slot_idx as u64) * 512),
                        )?;
                        if arena.arena().mutation_capacity_refusals > prev_mut_ref {
                            arena.access_record_refused_mass(shed.max(0) as u64);
                        }
                        daughter_id
                    } else {
                        inf.strain_id
                    };
                    inf.load_umol -= shed;
                    let ov = field.deposit_particles_with_access(
                        host.cell,
                        out_strain_id,
                        shed,
                        ledger,
                        Some(arena),
                    )?;
                    outcome.field_overflow_umol = outcome
                        .field_overflow_umol
                        .checked_add(ov)
                        .ok_or("host pathology mass counter overflow")?;
                    outcome.detritus_delta = outcome
                        .detritus_delta
                        .checked_add(ov)
                        .ok_or("host pathology mass counter overflow")?;
                    outcome.shed_umol = outcome
                        .shed_umol
                        .checked_add(shed)
                        .ok_or("host pathology mass counter overflow")?;
                }
            }

            host_state.infections[slot_idx] = Some(inf);
        }
    }

    // 4. Gentle stress-driven commensal microbiome turnover (`Particles` -> `Detritus`).
    if host.stress > 0.75 && host_state.microbiome_mass() > 0 {
        for slot_idx in 0..MICROBIOME_SLOTS {
            let (gid, mass) = host_state.microbiome[slot_idx];
            if gid != 0 && mass > 0 {
                let u = draw_f64(
                    seed,
                    tick,
                    host.host_id,
                    0x5000u64.wrapping_add(slot_idx as u64),
                );
                if u < 0.01 * (host.stress as f64) {
                    ledger.transfer(Pool::Particles, Pool::Detritus, Species::Organic, 1)?;
                    outcome.host_detritus_umol = outcome
                        .host_detritus_umol
                        .checked_add(1)
                        .ok_or("host pathology mass counter overflow")?;
                    outcome.detritus_delta = outcome
                        .detritus_delta
                        .checked_add(1)
                        .ok_or("host pathology mass counter overflow")?;
                    let rem = mass - 1;
                    host_state.microbiome[slot_idx] = if rem == 0 { (0, 0) } else { (gid, rem) };
                }
            }
        }
    }

    let total_spent_dec = atp_ledger.init.saturating_sub(&atp_ledger.rem);
    outcome.immune_atp_cost = immune_spent_dec.div_1000().to_f64_rne();
    outcome.replication_atp_cost = rep_spent_dec.div_1000().to_f64_rne();
    outcome.atp_cost = total_spent_dec.div_1000().to_f64_rne();

    let total_uj = atp_ledger.final_spent_uj();
    let rep_uj_out = rep_whole_uj.clamp(0, i128::from(total_uj)) as i64;
    outcome.atp_cost_uj = total_uj;
    outcome.replication_atp_cost_uj = rep_uj_out;
    outcome.immune_atp_cost_uj = total_uj - rep_uj_out;

    debug_assert_eq!(
        outcome.host_detritus_umol.checked_add(outcome.field_overflow_umol),
        Some(outcome.detritus_delta)
    );
    Ok(outcome)
}

/// Helper for computing deterministic noisy-complement initial key during de novo excision.
pub(crate) fn excised_key_from_genome(
    seed: u64,
    tick: u64,
    host_id: u64,
    genome: &Genome,
) -> (u64, u64) {
    let target = (draw(seed, tick, host_id, 0xE1C2) % 3) as usize;
    let flips = 1 + (draw(seed, tick, host_id, 0xE1C3) & 1) as u32; // 1 or 2 bits
    let key = flip_k_bits(
        !genome.surface_tags[target],
        flips,
        seed,
        tick,
        host_id,
        0xE1C4,
    );
    let neutral_seq = draw(seed, tick, host_id, 0xE1C5);
    (key, neutral_seq)
}

#[cfg(test)]
mod dec_dyadic_tests {
    use super::DecDyadic;

    #[test]
    fn exact_rne_conversions() {
        // Subnormal exact tie 2^-1075 rounds to even 0.0; strictly above tie rounds to 2^-1074.
        let half_sub = DecDyadic {
            num: super::BigUint::from_u64(1),
            p2: 1075,
            p5: 0,
        };
        assert_eq!(half_sub.to_f64_rne(), 0.0);

        let tiny_eps = DecDyadic {
            num: super::BigUint::from_u64(1),
            p2: 1080,
            p5: 0,
        };
        let above_tie = half_sub.add(&tiny_eps);
        assert_eq!(above_tie.to_f64_rne().to_bits(), 1u64);

        // Subnormal-to-normal carry: 2^-1022 - 2^-1075 rounds up to smallest normal 2^-1022.
        let two_m1022 = DecDyadic {
            num: super::BigUint::from_u64(1),
            p2: 1022,
            p5: 0,
        };
        let near_norm = two_m1022.saturating_sub(&half_sub);
        assert_eq!(near_norm.to_f64_rne().to_bits(), (1u64 << 52));

        // 9_007_199_254_740_993.980 -> exact single RNE 9_007_199_254_740_994.0 (no double rounding).
        let big_start = DecDyadic::from_f64_atp_uj(9_007_199_254_740_994.0);
        let big_rem = big_start.saturating_sub(&DecDyadic::from_u64(20));
        assert_eq!(
            big_rem.div_1000().to_f64_rne().to_bits(),
            (9_007_199_254_740_994.0f64).to_bits()
        );

        // Exact half-ulp ties at 2^53 + 1 (even LSB=0) and 2^53 + 3 (odd LSB=1).
        let tie_even = DecDyadic::from_u128((1u128 << 53) + 1);
        assert_eq!(tie_even.to_f64_rne(), ((1u64 << 53) as f64));
        let tie_odd = DecDyadic::from_u128((1u128 << 53) + 3);
        assert_eq!(tie_odd.to_f64_rne(), ((1u64 << 53) + 4) as f64);

        // f64::MAX exact round-trip.
        let max_d = DecDyadic::from_f64_nonneg(f64::MAX);
        assert_eq!(max_d.to_f64_rne().to_bits(), f64::MAX.to_bits());

        // Fast zero-alloc baseline_immune_atp_f64_rne matches DecDyadic bit-for-bit.
        for inv in [
            0.7f32,
            0.0f32,
            -0.5f32,
            1.0f32,
            1.5f32,
            f32::NAN,
            f32::INFINITY,
            f32::from_bits(1),
            0.125f32,
            0.375f32,
            0.625f32,
            0.875f32,
        ] {
            let clamped = if inv.is_finite() {
                inv.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let slow = DecDyadic::from_f32_nonneg(clamped)
                .mul_u64(20)
                .div_1000()
                .to_f64_rne();
            let fast = super::baseline_immune_atp_f64_rne(inv);
            assert_eq!(fast.to_bits(), slow.to_bits(), "inv={inv:?}");
        }
        assert_eq!(
            super::baseline_immune_atp_f64_rne(0.7f32).to_bits(),
            0x3f8c_ac08_28f5_c28f
        );
    }
}
