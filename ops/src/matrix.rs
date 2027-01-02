//! The matrix and dot instructions on a wave: where their operands are.

use super::wave::{Place, Shape, Step, Wave};
use crate::field::FieldName;
use crate::sem::dot::{Elem, Factor, Four};
use crate::sem::format::F32;
use crate::sem::matrix::{Form, Unit};

/// A matrix instruction: a form, and the unit that adds.
#[macro_export]
macro_rules! matrix {
    ($unit:ident, $form:expr) => {{
        use $crate::wave::{Step, Wave, Work};
        static FORM: Form = $form;
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
            $crate::matrix::multiply::<$unit, W>(&FORM, wave, step);
        }
        let compute = $crate::wave!(run).any_mode();
        let reserved = "its `cbsz` or `blgp` is reserved";
        compute
            .fields(FORM.fields)
            .refuses(|given| FORM.reserved(given), reserved)
    }};
}

/// A dot instruction: the unit, what the elements of both factors are, and which operands the
/// factors and the accumulator are.
#[macro_export]
macro_rules! dot {
    ($unit:ident, $a:expr, $b:expr, $places:expr) => {{
        use $crate::wave::{Step, Wave, Work};
        fn run<const W: usize>(wave: &mut Wave<W>, step: &Step<W>, _: &mut Work<W>) {
            $crate::matrix::dot::<$unit, W>([$a, $b], $places, wave, step);
        }
        $crate::wave::Compute {
            output: Some(<f32 as $crate::wave::Results>::modify),
            ..$crate::wave!(run).any_mode()
        }
    }};
}

/// The first of the VGPRs that an operand is.
fn row(place: Place) -> usize {
    match place {
        Place::Row(row) => row as usize,
        _ => unreachable!("the instruction tables ask for VGPRs here"),
    }
}

/// Runs `form`. Lanes that are off take part as the others do. (A `const` condition: the other wave size
/// is not even compiled.)
pub fn multiply<U: Unit, const W: usize>(form: &Form, wave: &mut Wave<W>, step: &Step<W>) {
    if const { W != U::LANES } {
        unreachable!("a unit of the other wave size");
    }
    let from = |n: usize| step.from[n].place;
    // C, A, the index or the scales, the fields.
    let (c, a, more) = if form.sparse { (0, 1, 3) } else { (2, 0, 3) };
    let fields = more
        + if form.scaled {
            2
        } else {
            usize::from(form.sparse)
        };
    let field = |name: FieldName| {
        let k = form.fields.iter().position(|f| *f == name);
        match k.map(|k| from(fields + k)) {
            Some(Place::Constant(x)) => x as usize,
            _ => 0,
        }
    };

    let [m, n, _] = form.shape;
    let target = U::SUM.target();
    let bits = target.bits() as usize;
    let mut d = [[0; W]; 32];
    let d = &mut d[..m * n * form.blocks * bits / (W * 32)];
    if let Place::Constant(x) = from(c) {
        // An inline constant, for every element: an integer from -16 to 64, or a float, of which an
        // integer is given the binary32. (LLVM makes one of a C of equal elements.)
        let float = f64::from_bits(x);
        let x = match target {
            _ if (-16..=64).contains(&(x as i64)) => x,
            Elem::Signed(_) => (float as f32).to_bits().into(),
            Elem::Float(f) => f.inline(float),
            _ => target.encode(float),
        };
        let x = if bits == 16 {
            (x & 0xFFFF) * 0x1_0001
        } else {
            x
        };
        for (n, to) in d.iter_mut().enumerate() {
            *to = [(x >> (n * 32 % bits)) as u32; W];
        }
    } else {
        d.copy_from_slice(&wave.vectors[row(from(c))..][..d.len()]);
    }

    // Which byte holds a scale is two bits, one of each field.
    let byte =
        |n: usize| field(FieldName::OpSel) >> n & 1 | (field(FieldName::OpSelHi) >> n & 1) << 1;
    let codes = |n: usize| [wave.vectors[row(from(more + n))].map(|x| x >> (8 * byte(n)) & 0xFF)];
    let scales = form.scaled.then(|| [codes(0), codes(1)]);
    let scales = scales.as_ref().map(|s| [&s[0][..], &s[1][..]]);
    let index = form.sparse.then(|| &wave.vectors[row(from(more))]);
    let sides = [a, a + 1].map(|n| &wave.vectors[row(from(n))..]);
    let mut options = form.options(field);
    options.flush = U::FLUSHES && wave.mode.env(F32).flush_in;
    form.run::<U, W>(&options, sides, index, scales, d);
    wave.vectors[row(step.to[0].place)..][..d.len()].copy_from_slice(d);
}

/// Element `n` of four dwords.
#[inline(always)]
fn nth(elem: Elem, from: [u64; 4], n: usize) -> Factor {
    let bits = elem.bits();
    elem.decode(from.map(|x| x >> (n as u32 * bits) & ((1 << bits) - 1)))
}

/// One step of `U` in every lane that is on.
#[inline(always)]
pub fn dot<U: Unit, const W: usize>(
    elems: [Elem; 2],
    [a, b, c]: [usize; 3],
    wave: &mut Wave<W>,
    step: &Step<W>,
) {
    if const { W != U::LANES } {
        unreachable!("a unit of the other wave size");
    }
    let one = Shape::new(1);
    let mut spread = [[[0; W]; 2]; 3];
    let [of_a, of_b, of_c] = &mut spread;
    let a = step.from[a].rows(wave, of_a, one)[0];
    let b = step.from[b].rows(wave, of_b, one)[0];
    let c = step.from[c].rows(wave, of_c, one)[0];
    let mut to = [0; W];
    for first in (0..W).step_by(4) {
        let four = |from: &[u32; W]| [0, 1, 2, 3].map(|l| u64::from(from[first + l]));
        let [a, b, c] = [a, b, c].map(four);
        let mut factors = [(Factor::ZERO, Factor::ZERO); 4];
        let count = 32 / elems[0].bits() as usize;
        for (k, to) in factors.iter_mut().enumerate().take(count) {
            *to = (nth(elems[0], a, k), nth(elems[1], b, k));
        }
        let c = Elem::Float(F32).decode(c).value;
        let Four(sum) = U::SUM.add(count, |k| factors[k], c, false);
        (0..4).for_each(|l| to[first + l] = (sum[l] as f32).to_bits());
    }
    step.to[0].row(wave, &to);
}
