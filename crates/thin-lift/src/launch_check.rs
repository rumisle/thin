//! Evaluate the prover's structured launch conditions against the bound values.
//! Missing operands stay unknown until the actual device addresses are available.

use thin_codegen::json::{self, Json};

fn number(j: &Json) -> Result<u128, String> {
    match j {
        Json::Int(n) => u128::try_from(*n).map_err(|_| "negative launch value".into()),
        _ => Err("expected a nonnegative integer in launch check".into()),
    }
}

fn list(j: &Json) -> Result<&[Json], String> {
    match j {
        Json::List(v) => Ok(v),
        _ => Err("malformed launch check".into()),
    }
}

fn optional_nat(j: &Json) -> Result<Option<u128>, String> {
    match j {
        Json::Null => Ok(None),
        _ => number(j).map(Some),
    }
}

fn nat(e: &Json, args: &[Json]) -> Result<Option<u128>, String> {
    let fail = || "launch arithmetic overflow or zero divisor".to_string();
    let node = list(e)?;
    match node {
        [Json::Str(op), n] if op == "lit" => Ok(Some(number(n)?)),
        [Json::Str(op), n] if op == "arg" => {
            let i = usize::try_from(number(n)?).map_err(|_| "launch argument index overflow")?;
            optional_nat(args.get(i).ok_or("missing launch argument slot")?)
        }
        [Json::Str(op), a] if op == "pow2" => match nat(a, args)? {
            None => Ok(None),
            Some(x) => Ok(Some(
                1u128
                    .checked_shl(u32::try_from(x).map_err(|_| fail())?)
                    .ok_or_else(fail)?,
            )),
        },
        [Json::Str(op), a, b] if op == "add" || op == "mul" => {
            match (nat(a, args)?, nat(b, args)?) {
                (Some(x), Some(y)) => Ok(Some(
                    if op == "add" {
                        x.checked_add(y)
                    } else {
                        x.checked_mul(y)
                    }
                    .ok_or_else(fail)?,
                )),
                _ => Ok(None),
            }
        }
        [Json::Str(op), a, b] if op == "div" || op == "mod" => {
            let d = number(b)?;
            if d == 0 {
                return Err(fail());
            }
            Ok(nat(a, args)?.map(|x| if op == "div" { x / d } else { x % d }))
        }
        _ => Err("unknown launch arithmetic operation".into()),
    }
}

fn holds(c: &Json, args: &[Json]) -> Result<Option<bool>, String> {
    let [Json::Str(op), a, b] = list(c)? else {
        return Err("malformed launch condition".into());
    };
    match op.as_str() {
        "and" | "or" => {
            let absorbing = op == "or";
            let x = holds(a, args)?;
            if x == Some(absorbing) {
                return Ok(x);
            }
            let y = holds(b, args)?;
            Ok(if y == Some(absorbing) {
                y
            } else {
                x.zip(y).map(|_| !absorbing)
            })
        }
        "dvd" => {
            let k = number(a)?;
            if k == 0 {
                return Err("zero launch divisor".into());
            }
            Ok(nat(b, args)?.map(|x| x % k == 0))
        }
        "le" | "lt" | "eq" => {
            Ok(nat(a, args)?
                .zip(nat(b, args)?)
                .map(|(x, y)| match op.as_str() {
                    "le" => x <= y,
                    "lt" => x < y,
                    _ => x == y,
                }))
        }
        _ => Err("unknown launch condition".into()),
    }
}

/// Validate the conditions and allocation extents of a proved launch contract.
/// On bind, the packed bytes are absent and unknown values are deferred. At launch,
/// also require exactly the kernarg bytes described by the theorem's layout.
pub fn check(plan: &str, args: &str, sizes: &str, kernarg: Option<&[u8]>) -> Result<(), String> {
    let plan = json::parse(plan)?;
    let args = json::parse(args)?;
    let sizes = json::parse(sizes)?;
    let args = list(&args)?;
    let field = |key| {
        plan.get(key)
            .ok_or_else(|| format!("missing launch check {key}"))
    };
    if field("version")? != &Json::Int(1) || list(field("arguments")?)?.len() != args.len() {
        return Err("unsupported launch check version or argument layout".into());
    }
    let validate = |proof: Option<bool>, what: &str| match proof {
        Some(true) => Ok(()),
        Some(false) => Err(format!("launch condition failed: {what}")),
        None if kernarg.is_some() => {
            Err(format!("launch condition could not be established: {what}"))
        }
        None => Ok(()),
    };
    for c in list(field("conditions")?)? {
        let [Json::Str(desc), clause] = list(c)? else {
            return Err("malformed launch condition".into());
        };
        validate(holds(clause, args)?, desc)?;
    }
    for r in list(field("regions")?)? {
        let [Json::Str(name), extent] = list(r)? else {
            return Err("malformed launch region".into());
        };
        let actual = optional_nat(sizes.get(name).unwrap_or(&Json::Null))?;
        validate(
            actual.zip(nat(extent, args)?).map(|(a, e)| e <= a),
            &format!("buffer {name} has the declared extent"),
        )?;
    }
    if let Some(bytes) = kernarg {
        if bytes.len() as u128 != number(field("kernarg_bytes")?)? {
            return Err("kernarg size does not match the proof".into());
        }
        let mut expected = vec![0; bytes.len()];
        let layout_err = || "malformed kernarg layout in proof".to_string();
        for f in list(field("kernarg")?)? {
            let [offset, width, value] = list(f)? else {
                return Err(layout_err());
            };
            let off = usize::try_from(number(offset)?).map_err(|_| layout_err())?;
            let width = usize::try_from(number(width)?).map_err(|_| layout_err())?;
            let end = off.checked_add(width).ok_or_else(layout_err)?;
            let dst = expected.get_mut(off..end).ok_or_else(layout_err)?;
            let n = nat(value, args)?.ok_or("kernarg value could not be established")?;
            let data = n.to_le_bytes();
            dst.copy_from_slice(data.get(..width).ok_or_else(layout_err)?);
        }
        if expected != bytes {
            return Err("packed kernargs do not match the proof's layout".into());
        }
    }
    Ok(())
}
