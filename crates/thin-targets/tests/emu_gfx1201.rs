//! gfx1201 instruction semantics on small synthetic programs.

use thin_emu::machine::cluster::{Cluster, Options};
use thin_emu::machine::facts::Facts;
use thin_emu::machine::memory::{Memory, Meta};
use thin_emu::machine::run::Machine;
use thin_emu::{Cause, EmuError};

const HEAD: &str = "s_load_b64 s[4:5], s[0:1], 0x0\ns_wait_kmcnt 0\nv_lshlrev_b32 v9, 2, v0\n";

/// Runs `body` on one 32-lane wave with `x` (`words` dwords, IPC when
/// `ipc`) at s[4:5] and v9 = lane · 4; returns x.
fn run_ipc(body: &str, words: usize, ipc: bool) -> Result<Vec<u32>, EmuError> {
    run_with(body, words, ipc, 0)
}

/// [`run_ipc`] with `private` scratch bytes per lane.
fn run_with(body: &str, words: usize, ipc: bool, private: u32) -> Result<Vec<u32>, EmuError> {
    let t = thin_targets::get(thin_targets::default_name()).expect("registered default target");
    let text = format!("{HEAD}{body}\ns_endpgm\n");
    let mut program = thin_emu::read_program(&text, t)?;
    program.private_bytes = private;
    let mut mem = Memory::default();
    let meta = Meta {
        ipc,
        ..Default::default()
    };
    let x = mem.alloc("x", 4 * words as u64, true, 0, meta)?;
    let kb = mem.alloc("kernarg", 8, false, 0, Default::default())?;
    let base = mem.bufs[x].base;
    mem.bufs[kb].data[..8].copy_from_slice(&base.to_le_bytes());
    let machine = Machine::new(program, Facts::of(t), 64, 0, 256)?;
    let mut c = Cluster::new(
        vec![machine],
        vec![vec![mem.bufs[kb].base]],
        (1, 1),
        1,
        Options::default(),
    );
    c.run(&mut mem, &mut thin_emu::Tables::default())?;
    Ok((0..words)
        .map(|i| u32::from_le_bytes(mem.bufs[x].data[4 * i..4 * i + 4].try_into().unwrap()))
        .collect())
}

fn run(body: &str) -> Vec<u32> {
    run_ipc(body, 32, false).unwrap()
}

#[test]
fn cmpx_writes_exec_only() {
    // EXEC lanes 0..7; the compare is true in every lane: EXEC stays 0xff
    // (inactive lanes 0), and VCC keeps its value.
    let x = run("s_mov_b32 vcc_lo, 0x1234\ns_mov_b32 exec_lo, 0xff\n\
         v_cmpx_le_u32 0, v0\ns_mov_b32 s6, exec_lo\ns_mov_b32 s7, vcc_lo\n\
         s_mov_b32 exec_lo, -1\nv_mov_b32 v1, s6\nv_mov_b32 v2, s7\n\
         v_cmp_eq_u32 vcc_lo, 1, v0\nv_cndmask_b32 v1, v1, v2, vcc_lo\n\
         global_store_b32 v9, v1, s[4:5]");
    assert_eq!(x[0], 0xff);
    assert_eq!(x[1], 0x1234);
    // Lanes 0..15 by a compare: the store runs in those only.
    let x = run("v_mov_b32 v1, 7\nv_cmpx_gt_u32 16, v0\nglobal_store_b32 v9, v1, s[4:5]");
    assert_eq!(
        x,
        (0..32)
            .map(|l| if l < 16 { 7 } else { 0 })
            .collect::<Vec<_>>()
    );
}

#[test]
fn permlane16_selects_by_nibble_and_skips_inactive_sources() {
    // lanesel s7:s6 = 0xfedcba98_76543210 reversed: lane i takes 15 − i.
    let body = "s_mov_b32 s6, 0x89abcdef\ns_mov_b32 s7, 0x01234567\n\
         v_add_nc_u32 v1, 100, v0\nv_mov_b32 v2, 1\n\
         s_mov_b32 exec_lo, 0xfffffffe\nv_permlane16_b32 v2, v1, s6, s7{}\n\
         s_mov_b32 exec_lo, -1\nglobal_store_b32 v9, v2, s[4:5]";
    let src = |l: usize| l - l % 16 + 15 - l % 16;
    for (sel, at15) in [("", 1), (" op_sel:[1,0]", 100), (" op_sel:[0,1]", 0)] {
        let x = run(&body.replace("{}", sel));
        for (l, v) in x.iter().enumerate() {
            let want = match l {
                0 => 1,     // inactive: unwritten
                15 => at15, // its source lane 0 is inactive
                _ => 100 + src(l) as u32,
            };
            assert_eq!(*v, want, "{sel:?} lane {l}");
        }
    }
}

fn bits(text: &[&str]) -> Vec<u32> {
    text.iter()
        .map(|t| match *t {
            "qnan" => 0x7FC0_0000,
            "snan" => 0x7F80_0001,
            "-0" => 0x8000_0000,
            v => v.parse::<f32>().unwrap().to_bits(),
        })
        .collect()
}

/// One three-operand op on lane 0's (x, y, z).
fn three(op: &str, x: u32, y: u32, z: u32) -> u32 {
    let body = format!(
        "v_mov_b32 v1, {x:#x}\nv_mov_b32 v2, {y:#x}\nv_mov_b32 v3, {z:#x}\n\
         {op} v4, v1, v2, v3\nglobal_store_b32 v9, v4, s[4:5]"
    );
    run(&body)[0]
}

#[test]
fn three_operand_min_max_med() {
    let q = 0x7FC0_0000;
    let cases: [(&str, [&str; 3], u32); 12] = [
        ("v_med3_num_f32", ["3", "1", "2"], 2.0f32.to_bits()),
        ("v_med3_num_f32", ["1", "qnan", "2"], 1.0f32.to_bits()),
        ("v_med3_num_f32", ["-0", "0", "0"], 0),
        ("v_med3_num_f32", ["0", "-0", "-0"], 0x8000_0000),
        ("v_max3_num_f32", ["qnan", "qnan", "1"], 1.0f32.to_bits()),
        ("v_min3_num_f32", ["0", "-0", "1"], 0x8000_0000),
        ("v_minimum3_f32", ["1", "qnan", "0"], q),
        ("v_minimum3_f32", ["snan", "1", "2"], 0x7FC0_0001), // quieted, payload kept (the GPU)
        ("v_minimum3_f32", ["0", "-0", "1"], 0x8000_0000),
        ("v_maximum3_f32", ["-0", "0", "-1"], 0),
        ("v_maximum3_f32", ["1", "3", "2"], 3.0f32.to_bits()),
        ("v_minimum3_f32", ["2", "1", "3"], 1.0f32.to_bits()),
    ];
    for (op, args, want) in cases {
        let v = bits(&args);
        assert_eq!(three(op, v[0], v[1], v[2]), want, "{op} {args:?}");
    }
}

#[test]
fn ipc_needs_device_scope_or_a_non_temporal_hint() {
    let store = |fields: &str| {
        run_ipc(
            &format!("v_mov_b32 v1, 5\nglobal_store_b32 v9, v1, s[4:5]{fields}"),
            32,
            true,
        )
    };
    for ok in [
        " scope:SCOPE_DEV",
        " scope:SCOPE_SYS",
        " th:TH_STORE_NT",
        " th:TH_STORE_NT_WB",
    ] {
        assert_eq!(store(ok).expect(ok)[3], 5, "{ok}");
    }
    for bad in ["", " scope:SCOPE_SE", " th:TH_STORE_HT"] {
        let e = store(bad).expect_err(bad);
        assert_eq!(e.cause, Some(Cause::Ipc), "{bad}: {}", e.message);
        // message with reading of its policy phrase.
        assert_eq!(
            e.message,
            format!(
                "global_store_b32 v9, v1, s[4:5]{bad}: accesses the IPC buffer x without \
                 scope ≥ SCOPE_DEV or a non-temporal th (another rank's view)"
            )
        );
    }
}

#[test]
fn a_scalar_load_of_an_ipc_buffer_needs_device_scope() {
    let load = |fields: &str| {
        run_ipc(
            &format!("s_load_b32 s8, s[4:5], 0x0{fields}\ns_wait_kmcnt 0"),
            32,
            true,
        )
    };
    load(" scope:SCOPE_DEV").expect("device scope");
    let e = load("").expect_err("no scope");
    assert_eq!(e.cause, Some(Cause::Ipc), "{}", e.message);
}

#[test]
fn returning_atomics_count_on_load_and_cmpstore_takes_the_new_value_first() {
    // A returning atomic: the old value comes back after the load wait.
    let x = run_ipc(
        "v_mov_b32 v1, 3\nglobal_store_b32 v9, v1, s[4:5]\ns_wait_storecnt 0\n\
         v_mov_b32 v2, 4\nglobal_atomic_add_u32 v3, v9, v2, s[4:5] th:TH_ATOMIC_RETURN\n\
         s_wait_loadcnt 0\nglobal_store_b32 v9, v3, s[4:5] offset:128",
        64,
        false,
    )
    .unwrap();
    assert_eq!((x[0], x[32]), (7, 3));
    // ds_cmpstore_rtn_b32 d, addr, data, cmp: data the new value.
    let x = run(
        "v_mov_b32 v1, 0\nv_mov_b32 v2, 9\nds_store_b32 v9, v2\ns_wait_dscnt 0\n\
         v_mov_b32 v3, 11\nv_mov_b32 v4, 9\nds_cmpstore_rtn_b32 v5, v9, v3, v4\n\
         s_wait_dscnt 0\nds_load_b32 v6, v9\ns_wait_dscnt 0\n\
         v_lshl_or_b32 v7, v5, 8, v6\nglobal_store_b32 v9, v7, s[4:5]",
    );
    assert_eq!(x[0], 9 << 8 | 11);
}

/// Two ranks over one memory (the scope model on): rank 0 stores 7 at
/// SCOPE_CU, runs `wb` and stays busy; rank 1, later, loads at SCOPE_DEV. Only a
/// SCOPE_SYS write-back reaches the L2.
fn two_ranks(wb: &str) -> Result<(), EmuError> {
    let t = thin_targets::get(thin_targets::default_name()).expect("registered default target");
    let text = format!(
        "s_load_b32 s10, s[0:1], 0x0\ns_load_b64 s[4:5], s[0:1], 0x8\ns_wait_kmcnt 0\n\
         v_mov_b32 v6, 0\nv_mov_b32 v3, 7\ns_cmp_eq_u32 s10, 0\ns_cbranch_scc0 rank1\n\
         global_store_b32 v6, v3, s[4:5]\n{wb}\ns_wait_storecnt 0\ns_mov_b32 s11, 1000\n\
         busy:\ns_sub_co_u32 s11, s11, 1\ns_cmp_lg_u32 s11, 0\ns_cbranch_scc1 busy\ns_endpgm\n\
         rank1:\nglobal_load_b32 v4, v6, s[4:5] scope:SCOPE_DEV\ns_wait_loadcnt 0\ns_endpgm\n"
    );
    let program = thin_emu::read_program(&text, t)?;
    let mut mem = Memory::default();
    let buf = mem.alloc("buf", 64, true, 0, Meta::default())?;
    let base = mem.bufs[buf].base;
    let (mut machines, mut launches) = (Vec::new(), Vec::new());
    for r in 0..2usize {
        let k = mem.alloc(&format!("kernarg{r}"), 16, false, 0, Meta::default())?;
        mem.bufs[k].data[..4].copy_from_slice(&(r as u32).to_le_bytes());
        mem.bufs[k].data[8..16].copy_from_slice(&base.to_le_bytes());
        launches.push(vec![mem.bufs[k].base]);
        let mut m = Machine::new(program.clone(), Facts::of(t), 8, 0, 0)?;
        m.rank = r;
        machines.push(m);
    }
    let options = Options {
        skew: vec![0, 5],
        ..Options::default()
    };
    let mut c = Cluster::new(machines, launches, (1, 1), 1, options);
    c.run(&mut mem, &mut thin_emu::Tables::default())
}

#[test]
fn only_a_system_scope_write_back_reaches_the_l2() {
    two_ranks("global_wb scope:SCOPE_SYS").expect("written back");
    for wb in ["global_wb scope:SCOPE_DEV", "global_wb", "s_nop 0"] {
        let e = two_ranks(wb).expect_err(wb);
        assert_eq!(e.cause, Some(Cause::Scope), "{wb}: {}", e.message);
    }
}

/// Lane l's dword d of an operand: a hash of (l, d, salt).
fn word(l: usize, d: usize, salt: u32) -> u32 {
    let mut h = (l as u32).wrapping_mul(0x9E37_79B9) ^ (d as u32).wrapping_mul(0x85EB_CA6B) ^ salt;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^ h >> 12
}

/// Runs one matrix op with A (v[10:..]) and B (v[20:..]) made by `a` and
/// `b` (through x: A's dwords, then B's at 2048, lane-major, 8 dwords a
/// lane); returns D's dwords, lane-major.
fn wmma_out(
    op: &str,
    ad: usize,
    bd: usize,
    dd: usize,
    a: &dyn Fn(usize, usize) -> u32,
    b: &dyn Fn(usize, usize) -> u32,
) -> Vec<u32> {
    let t = thin_targets::get(thin_targets::default_name()).expect("registered default target");
    let text = format!(
        "s_load_b64 s[4:5], s[0:1], 0x0\ns_wait_kmcnt 0\nv_lshlrev_b32 v9, 5, v0\n\
         global_load_b128 v[10:13], v9, s[4:5]\nglobal_load_b128 v[14:17], v9, s[4:5] offset:16\n\
         global_load_b128 v[20:23], v9, s[4:5] offset:2048\n\
         global_load_b128 v[24:27], v9, s[4:5] offset:2064\ns_wait_loadcnt 0\n\
         {op}\n\
         global_store_b128 v9, v[30:33], s[4:5] offset:4096\n\
         global_store_b128 v9, v[34:37], s[4:5] offset:4112\ns_wait_storecnt 0\ns_endpgm\n",
        op = op
            .replace("A", &format!("v[10:{}]", 9 + ad))
            .replace("B", &format!("v[20:{}]", 19 + bd))
            .replace("D", &format!("v[30:{}]", 29 + dd))
    );
    let program = thin_emu::read_program(&text, t).unwrap();
    let mut mem = Memory::default();
    let x = mem.alloc("x", 8192, true, 0, Meta::default()).unwrap();
    for l in 0..32 {
        for d in 0..8 {
            let at = 32 * l + 4 * d;
            mem.bufs[x].data[at..at + 4].copy_from_slice(&a(l, d).to_le_bytes());
            let bt = 2048 + at;
            mem.bufs[x].data[bt..bt + 4].copy_from_slice(&b(l, d).to_le_bytes());
        }
    }
    let kb = mem.alloc("kernarg", 8, false, 0, Meta::default()).unwrap();
    let base = mem.bufs[x].base;
    mem.bufs[kb].data[..8].copy_from_slice(&base.to_le_bytes());
    let machine = Machine::new(program, Facts::of(t), 64, 0, 0).unwrap();
    let mut c = Cluster::new(
        vec![machine],
        vec![vec![mem.bufs[kb].base]],
        (1, 1),
        1,
        Options::default(),
    );
    c.run(&mut mem, &mut thin_emu::Tables::default()).unwrap();
    (0..32 * 8)
        .map(|i| {
            let at = 4096 + 4 * i;
            u32::from_le_bytes(mem.bufs[x].data[at..at + 4].try_into().unwrap())
        })
        .collect()
}

/// Element e (of `bits`) of lane l's dwords of an operand made by `f`.
fn elem(f: &dyn Fn(usize, usize) -> u32, l: usize, e: usize, bits: usize) -> u32 {
    (f(l, e * bits / 32) >> (e * bits % 32)) & (u32::MAX >> (32 - bits))
}

#[test]
fn wmma_iu8_is_exact_and_signed_by_neg_lo() {
    let a = |l: usize, d: usize| word(l, d, 5);
    let b = |l: usize, d: usize| word(l, d, 77);
    for (mods, signed) in [("", false), (" neg_lo:[1,1,0]", true)] {
        let out = wmma_out(
            &format!("v_wmma_i32_16x16x16_iu8 D, A, B, 0{mods}"),
            2,
            2,
            8,
            &a,
            &b,
        );
        let v = |x: u32| {
            if signed {
                i64::from(x as u8 as i8)
            } else {
                i64::from(x)
            }
        };
        for l in 0..32 {
            let (j, h) = (l % 16, l / 16);
            for e in 0..8 {
                let i = 8 * h + e;
                let sum: i64 = (0..16)
                    .map(|k| {
                        let (kh, ke) = (k / 8, k % 8);
                        v(elem(&a, i + 16 * kh, ke, 8)) * v(elem(&b, j + 16 * kh, ke, 8))
                    })
                    .sum();
                assert_eq!(out[8 * l + e], sum as u32, "{mods} D[{i}][{j}]");
            }
        }
    }
}

/// The f16 value of a pattern (finite inputs only here).
fn f16v(h: u32) -> f64 {
    let (s, ex, m) = ((h >> 15) & 1, (h >> 10) & 31, f64::from(h & 1023));
    let v = if ex == 0 {
        m * 2f64.powi(-24)
    } else {
        (1.0 + m / 1024.0) * 2f64.powi(ex as i32 - 15)
    };
    if s == 1 {
        -v
    } else {
        v
    }
}

#[test]
fn wmma_f32_places_every_element_by_the_dot_unit() {
    // Finite f16 inputs (exponent field below 31), sums that round in f32:
    // each D element of the whole WMMA is the dot unit's four steps over its
    // row and column (k in 0..4, 8..12, 4..8, 12..16; measured on gfx1201,
    // tests/hw/test_wmma.py test_random_f16_and_bf16_sums_are_the_gpus).
    use thin_emu::machine::dot::{step, Step, F16, F32};
    let a = |l: usize, d: usize| word(l, d, 5) & 0xBBFF_BBFF;
    let b = |l: usize, d: usize| word(l, d, 77) & 0xBBFF_BBFF;
    let out = wmma_out("v_wmma_f32_16x16x16_f16 D, A, B, 0", 4, 4, 8, &a, &b);
    let mut ordered_differs = 0;
    for l in 0..32 {
        let (j, h) = (l % 16, l / 16);
        for e in 0..8 {
            let i = 8 * h + e;
            let (mut ab, mut bb) = (vec![], vec![]);
            for k in 0..16 {
                let (kh, ke) = (k / 8, k % 8);
                ab.push(elem(&a, i + 16 * kh, ke, 16));
                bb.push(elem(&b, j + 16 * kh, ke, 16));
            }
            let mut want = 0;
            for s0 in [0, 8, 4, 12] {
                want = step(
                    &ab[s0..s0 + 4],
                    &bb[s0..s0 + 4],
                    want,
                    Step::new(F16, F16, F32),
                );
            }
            let got = out[8 * l + e];
            assert_eq!(got, want, "D[{i}][{j}]: {got:#x} want {want:#x}");
            let ordered: f64 = ab.iter().zip(&bb).map(|(x, y)| f16v(*x) * f16v(*y)).sum();
            ordered_differs += usize::from((ordered as f32).to_bits() != got);
        }
    }
    // The inputs' sums round: the dot unit is not the ordered sum here.
    assert!(ordered_differs > 0);
}

/// D = A·B + C with C preset to `c` in every element (v[30:37]).
fn wmma_with_c(
    op: &str,
    ad: usize,
    a: &dyn Fn(usize, usize) -> u32,
    b: &dyn Fn(usize, usize) -> u32,
    c: u32,
) -> Vec<u32> {
    let movs: String = (30..38)
        .map(|r| format!("v_mov_b32 v{r}, {c:#x}\n"))
        .collect();
    wmma_out(&format!("{movs}{op}"), ad, ad, 8, a, b)
}

#[test]
fn wmma_fp8_ignores_cs_neg_and_abs() {
    // Measured on gfx1201: neg_lo / neg_hi on C change an f16 WMMA's C,
    // not an fp8 one's.
    let zero = |_: usize, _: usize| 0;
    for mods in [" neg_lo:[0,0,1]", " neg_hi:[0,0,1]"] {
        let op = format!("v_wmma_f32_16x16x16_fp8_fp8 D, A, B, D{mods}");
        let out = wmma_with_c(&op, 2, &zero, &zero, 0xbf80_0000);
        assert!(out.iter().all(|&d| d == 0xbf80_0000), "{mods}");
    }
    let op = "v_wmma_f32_16x16x16_f16 D, A, B, D neg_lo:[0,0,1]";
    let out = wmma_with_c(op, 4, &zero, &zero, 0xbf80_0000);
    assert!(out.iter().all(|&d| d == 0x3f80_0000));
}

#[test]
fn wmma_iu8_clamp_saturates_each_half_of_k() {
    // Signed: k 0..8 add 8·127·127 to C = 2^31 - 16, saturating; k 8..16
    // then add 8·(−128)·127 (measured on gfx1201). Without clamp the sum
    // wraps.
    let a = |l: usize, _: usize| if l < 16 { 0x7f7f_7f7f } else { 0x8080_8080 };
    let b = |_: usize, _: usize| 0x7f7f_7f7f;
    let run = |m: &str| {
        let op = format!("v_wmma_i32_16x16x16_iu8 D, A, B, D neg_lo:[1,1,0]{m}");
        wmma_with_c(&op, 2, &a, &b, 0x7fff_fff0)
    };
    assert!(run(" clamp").iter().all(|&d| d == 0x7ffe_03ff));
    assert!(run("").iter().all(|&d| d == 0x7fff_fbf8));
}

/// `run` with 64 dwords of x.
fn run_wide(body: &str) -> Vec<u32> {
    run_ipc(body, 64, false).unwrap()
}

/// Lane 0's scalar result: `body` leaves it in s20.
fn scalar(body: &str) -> u32 {
    run(&format!(
        "{body}\nv_mov_b32 v1, s20\nglobal_store_b32 v9, v1, s[4:5]"
    ))[0]
}

/// SCC after `body`, as 0 / 1.
fn scc(body: &str) -> u32 {
    scalar(&format!("{body}\ns_cselect_b32 s20, 1, 0"))
}

// The cases below are from hardware captures on gfx1201.

#[test]
fn scalar_float_compares_are_ieee() {
    let cmp = |op: &str, a: u32, b: u32| {
        scc(&format!(
            "s_mov_b32 s12, {a:#x}\ns_mov_b32 s13, {b:#x}\n{op} s12, s13"
        ))
    };
    // 0x1526ca1c (> 0) < 0xe08b79c7 (< 0) is false; as integers it is true.
    assert_eq!(cmp("s_cmp_lt_f32", 0x1526_ca1c, 0xe08b_79c7), 0);
    assert_eq!(cmp("s_cmp_lt_f32", 0x8fe7_2b04, 0x7e65_25c4), 1);
    // NaN: equal bits do not compare equal; lg is ordered.
    assert_eq!(cmp("s_cmp_eq_f32", 0x7fc0_0000, 0x7fc0_0000), 0);
    assert_eq!(cmp("s_cmp_lg_f32", 0x7fa5_0c72, 0xc007_49a5), 0);
    assert_eq!(cmp("s_cmp_neq_f32", 0x7fa5_0c72, 0xc007_49a5), 1);
}

#[test]
fn scalar_min_max_set_scc_when_the_first_source_is_strictly_selected() {
    let mm = |op: &str, a: u32, b: u32| {
        scc(&format!(
            "s_mov_b32 s12, {a:#x}\ns_mov_b32 s13, {b:#x}\n{op} s14, s12, s13"
        ))
    };
    for op in ["s_max_i32", "s_max_u32", "s_min_i32", "s_min_u32"] {
        assert_eq!(mm(op, 1, 1), 0, "{op} of equal sources");
    }
    assert_eq!(mm("s_max_i32", 2, 1), 1);
    assert_eq!(mm("s_min_u32", 1, 2), 1);
}

#[test]
fn sixteen_bit_vector_compares_read_the_low_halves() {
    let x = run("v_mov_b32 v2, 0x00000000\nv_mov_b32 v3, 0x01000000\n\
         v_cmp_eq_u16 vcc_lo, v2, v3\nv_cndmask_b32 v1, 0, 1, vcc_lo\n\
         global_store_b32 v9, v1, s[4:5]");
    assert_eq!(x[0], 1);
    let x = run("v_mov_b32 v2, 0xf1e69e9c\nv_mov_b32 v3, 0x3966d10a\n\
         v_cmp_lt_u16 vcc_lo, v2, v3\nv_cndmask_b32 v1, 0, 1, vcc_lo\n\
         global_store_b32 v9, v1, s[4:5]");
    assert_eq!(x[0], 1);
}

#[test]
fn a_scalar_buffer_load_reads_zero_past_num_records() {
    // x[1] = 0x1111, x[2] = 0x2222; a raw buffer over x of NUM_RECORDS
    // bytes: a dword is read when its offset + 4 <= NUM_RECORDS.
    let load = |records: u32| {
        run(&format!(
            "v_mov_b32 v1, 0x1111\nv_mov_b32 v2, 0x2222\nv_mov_b32 v3, 4\n\
             global_store_b32 v3, v1, s[4:5]\nglobal_store_b32 v3, v2, s[4:5] offset:4\n\
             s_wait_storecnt 0\n\
             s_mov_b32 s12, s4\ns_and_b32 s13, s5, 0xffff\ns_mov_b32 s14, {records}\n\
             s_mov_b32 s15, 0x30020000\n\
             s_buffer_load_b64 s[16:17], s[12:15], 0x4\ns_wait_kmcnt 0\n\
             v_mov_b32 v1, s16\nv_mov_b32 v2, s17\nv_mov_b32 v3, 64\n\
             global_store_b64 v3, v[1:2], s[4:5]"
        ))[16..18]
            .to_vec()
    };
    assert_eq!(load(12), [0x1111, 0x2222]);
    assert_eq!(load(8), [0x1111, 0]);
    assert_eq!(load(6), [0, 0]);
}

#[test]
fn div_scale_decides_by_exponents() {
    // (S0, S1, S2) -> (D, VCC), captured.
    type Case = ((u32, u32, u32), (u32, u32));
    let cases: [Case; 6] = [
        // The quotient's exponent 96 below: VCC, the numerator scaled.
        ((0x3735_dbc7, 0xe712_fe43, 0x3735_dbc7), (0x5735_dbc7, 1)),
        // ... and the denominator left as it is.
        ((0xed83_26b6, 0xed83_26b6, 0xbd33_1b12), (0xed83_26b6, 1)),
        // A random S0 is scaled as a numerator.
        ((0x9e8d_d73c, 0xfbfd_4914, 0xbc02_cdce), (0xbe8d_d73c, 1)),
        // A NaN S1 (exponent 255): S0 scaled by 2^-64, out of range: ∞.
        ((0x13e3_dcd5, 0xff85_0fa1, 0x7787_7f75), (0x7f80_0000, 0)),
        // Both 1/S1 and the quotient small: the denominator by 2^-64.
        ((0x7f7f_ffff, 0x7f7f_ffff, 0x0000_0001), (0x5f7f_ffff, 1)),
        // A zero: the default NaN, VCC by the exponents.
        ((0x8000_0000, 0x8000_0000, 0x3400_0000), (0xffc0_0000, 1)),
    ];
    for ((a, b, c), want) in cases {
        let x = run_wide(&format!(
            "v_mov_b32 v2, {a:#x}\nv_mov_b32 v3, {b:#x}\nv_mov_b32 v4, {c:#x}\n\
             v_div_scale_f32 v8, vcc_lo, v2, v3, v4\nv_cndmask_b32 v1, 0, 1, vcc_lo\n\
             global_store_b32 v9, v8, s[4:5]\nglobal_store_b32 v9, v1, s[4:5] offset:128"
        ));
        assert_eq!((x[0], x[32]), want, "{a:#x} {b:#x} {c:#x}");
    }
}

#[test]
fn div_fmas_scales_before_it_rounds() {
    // S0 · S1 overflows f32; with VCC the quotient is scaled back in range.
    let x = run(
        "v_mov_b32 v2, 0xfdfcc56e\nv_mov_b32 v3, 0x44635bc8\nv_mov_b32 v4, 0x861250ab\n\
         s_mov_b32 vcc_lo, -1\nv_div_fmas_f32 v8, v2, v3, v4\nglobal_store_b32 v9, v8, s[4:5]",
    );
    assert_eq!(x[0], 0xe2e0_7db0);
}

#[test]
fn cvt_pk_f32_fp8_op_sel_reads_the_high_word() {
    let x = run_wide(
        "v_mov_b32 v2, 0xd2bb52c8\nv_cvt_pk_f32_fp8_e64 v[10:11], v2 op_sel:[1,0]\n\
         v_lshlrev_b32 v12, 3, v0\nglobal_store_b64 v12, v[10:11], s[4:5]",
    );
    assert_eq!(&x[..2], &[0xbfb0_0000, 0xc120_0000]);
}

#[test]
fn f64_transcendentals_are_refused() {
    let err = run_ipc("v_rcp_f64 v[2:3], v[4:5]", 32, false).unwrap_err();
    assert!(
        err.message.contains("approximation is not modelled"),
        "{}",
        err.message
    );
}

#[test]
fn a_wave32_vcc_pair_is_vcc_lo_and_vcc_hi() {
    let x = run(
        "s_mov_b32 vcc_lo, 1\ns_mov_b32 vcc_hi, 2\ns_mov_b64 s[20:21], vcc\n\
         s_mov_b64 vcc, s[20:21]\ns_mov_b32 s22, vcc_hi\n\
         v_mov_b32 v1, s20\nv_mov_b32 v2, s22\nv_add_nc_u32 v1, v1, v2\n\
         global_store_b32 v9, v1, s[4:5]",
    );
    assert_eq!(x[0], 3);
}

/// v8's lane-0 value after `line` on v2..v4 = `a`.
fn vop(line: &str, a: [u32; 3], old8: u32) -> u32 {
    run(&format!(
        "v_mov_b32 v2, {:#x}\nv_mov_b32 v3, {:#x}\nv_mov_b32 v4, {:#x}\n\
         v_mov_b32 v8, {old8:#x}\n{line}\nglobal_store_b32 v9, v8, s[4:5]",
        a[0], a[1], a[2]
    ))[0]
}

#[test]
fn minmax_takes_the_min_first() {
    // V_MINMAX_* = max(min(S0, S1), S2), V_MAXMIN_* the other way.
    let a = [0xacbc_7fef, 0xd0e0_fed5, 0x6ee7_8eb0];
    assert_eq!(vop("v_minmax_i32 v8, v2, v3, v4", a, 0), 0x6ee7_8eb0);
    assert_eq!(vop("v_maxmin_i32 v8, v2, v3, v4", a, 0), 0xd0e0_fed5);
    assert_eq!(vop("v_maxmin_u32 v8, v2, v3, v4", a, 0), 0x6ee7_8eb0);
    assert_eq!(vop("v_minmax_u32 v8, v2, v3, v4", a, 0), 0xacbc_7fef);
    let f = [0x09be_1582, 0x3151_d9de, 0xd152_7735];
    assert_eq!(vop("v_minmax_num_f32 v8, v2, v3, v4", f, 0), 0x09be_1582);
    assert_eq!(vop("v_maxmin_num_f32 v8, v2, v3, v4", f, 0), 0xd152_7735);
}

#[test]
fn min_num_f64_drops_a_signaling_nan() {
    let x = run("v_mov_b32 v2, 0xa97a3a28\nv_mov_b32 v3, 0x10bc04ef\n\
         v_mov_b32 v4, 0x6765cb58\nv_mov_b32 v5, 0xfff11c32\n\
         v_min_num_f64 v[2:3], v[2:3], v[4:5]\nglobal_store_b32 v9, v3, s[4:5]");
    assert_eq!(x[0], 0x10bc_04ef);
}

#[test]
fn vop3_clamp_saturates_integer_subtraction() {
    let sub = |a, b| vop("v_sub_nc_u32_e64 v8, v2, v3 clamp", [a, b, 0], 0);
    assert_eq!(sub(0x656e_3789, 0x6c32_d4eb), 0);
    assert_eq!(sub(0x27ee_62d4, 0x192d_4bb7), 0x0ec1_171d);
}

#[test]
fn fma_mixlo_rounds_to_the_low_half() {
    let line = "v_fma_mixlo_f16 v8, v2, v3, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0]";
    // 2^-7 · 2048 (f16, the high half) + a tiny f32: 16 = 0x4c00.
    let a = [0x3c00_0000, 0x6800_8000, 0x8001_8000];
    assert_eq!(vop(line, a, 0xdead_0002), 0xdead_4c00);
    // Out of range: -∞.
    let a = [0xc067_980c, 0xeaa9_c79b, 0xfc6c_c4b1];
    assert_eq!(vop(line, a, 0x6cd0_d127), 0x6cd0_fc00);
}

#[test]
fn fma_mix_neg_negates_the_source() {
    let line = "v_fma_mix_f32 v8, -v2, v3, v4 op_sel:[0,1,0] op_sel_hi:[0,1,0]";
    // -(1/128) · 2048 + tiny = -16.
    let a = [0x3c00_0000, 0x6800_8000, 0x8001_8000];
    assert_eq!(vop(line, a, 0), 0xc180_0000);
}

#[test]
fn pk_shifts_pick_halves_by_op_sel() {
    let line = "v_pk_lshlrev_b16 v8, v2, v3 op_sel_hi:[0,1]";
    assert_eq!(vop(line, [0x2b61_632e, 0x46cd_a481, 0], 0), 0x4000_4000);
    assert_eq!(vop(line, [0x6fca_75a1, 0x7fd8_d685, 0], 0), 0xffb0_ad0a);
}

#[test]
fn mul_dx9_zero_gives_zero_for_a_zero_source() {
    let line = "v_mul_dx9_zero_f32 v8, v2, v3";
    assert_eq!(vop(line, [0x8000_0000, 0x7f80_0000, 0], 0), 0);
    assert_eq!(vop(line, [0x7fc0_0000, 0, 0], 0), 0);
    assert_eq!(vop(line, [0x4000_0000, 0x4040_0000, 0], 0), 0x40c0_0000);
}

#[test]
fn sixteen_bit_conversions_keep_the_high_half() {
    // -2.5 (f16 0xc100) to i16: -2, the high half kept.
    assert_eq!(
        vop("v_cvt_i16_f16 v8, v2", [0xc100, 0, 0], 0x1234_0000),
        0x1234_fffe
    );
    assert_eq!(vop("v_cvt_u16_f16 v8, v2", [0xfc00, 0, 0], 0), 0);
    assert_eq!(
        vop("v_cvt_f16_i16 v8, v2", [0xfffe, 0, 0], 0x5678_0000),
        0x5678_c000
    );
}

#[test]
fn scalar_transcendentals_write_an_sgpr() {
    assert_eq!(
        scalar("s_mov_b32 s12, 0x0c393a10\nv_s_rcp_f32 s20, s12"),
        0x72b0_e84e
    );
}

#[test]
fn a_scalar_load_writes_vcc_halves() {
    // The kernarg's first dword (x's address, low half) into vcc_hi.
    let x = run("s_load_b32 vcc_hi, s[0:1], 0x0\ns_wait_kmcnt 0\n\
         s_mov_b32 s6, vcc_hi\ns_sub_co_u32 s20, s6, s4\nv_mov_b32 v1, s20\n\
         global_store_b32 v9, v1, s[4:5]");
    assert_eq!(x[0], 0);
}

#[test]
fn buffer_float_atomics_add_in_memory() {
    let add = |op: &str, mem: u32, data: u32| {
        run(&format!(
            "v_mov_b32 v1, {mem:#x}\nv_mov_b32 v3, 0\nglobal_store_b32 v3, v1, s[4:5]\n\
             s_wait_storecnt 0\n\
             s_mov_b32 s12, s4\ns_and_b32 s13, s5, 0xffff\ns_mov_b32 s14, 4\n\
             s_mov_b32 s15, 0x30020000\nv_mov_b32 v2, {data:#x}\n\
             s_mov_b32 exec_lo, 1\n{op} v2, v3, s[12:15], null offen\ns_wait_storecnt 0"
        ))[0]
    };
    // 1.5 + 2.25 = 3.75.
    assert_eq!(
        add("buffer_atomic_add_f32", 0x3fc0_0000, 0x4010_0000),
        0x4070_0000
    );
    // Per half: 1 + 1 = 2, 0.5 + -0.5 = +0.
    assert_eq!(
        add("buffer_atomic_pk_add_f16", 0x3800_3c00, 0xb800_3c00),
        0x0000_4000
    );
}

#[test]
fn not_saveexec_inverts_one_side() {
    // EXEC = 0xff; S0 = 0xf0f: not0 gives ~S0 & EXEC, not1 S0 & ~EXEC; the
    // destination is the old EXEC.
    let run_op = |op: &str| {
        scalar(&format!(
            "s_mov_b32 exec_lo, 0xff\ns_mov_b32 s12, 0xf0f\n{op} s13, s12\n\
             s_mov_b32 s20, exec_lo\ns_mov_b32 exec_lo, -1\ns_lshl_b32 s13, s13, 16\n\
             s_or_b32 s20, s20, s13"
        ))
    };
    assert_eq!(run_op("s_and_not0_saveexec_b32"), 0x00ff_00f0);
    assert_eq!(run_op("s_and_not1_saveexec_b32"), 0x00ff_0f00);
}

#[test]
fn sixteen_bit_integer_ops_keep_the_high_half() {
    assert_eq!(
        vop("v_add_nc_u16 v8, v2, v3", [0xffff, 0x0002, 0], 0xabcd_0000),
        0xabcd_0001
    );
    assert_eq!(
        vop("v_ashrrev_i16 v8, v2, v3", [1, 0x8000, 0], 0x1111_0000),
        0x1111_c000
    );
}

#[test]
fn cvt_f32_fp8_byte_sel_reads_that_byte() {
    // 0x40 (fp8 E4M3) = 2.0 in byte 2.
    assert_eq!(
        vop(
            "v_cvt_f32_fp8_e64 v8, v2 byte_sel:2",
            [0x0040_0000, 0, 0],
            0
        ),
        0x4000_0000
    );
}

#[test]
fn sixty_four_bit_constants_extend_by_type() {
    // v_mad_co_u64_u32: 3 · 5 + 0x80 (zero-extended).
    let x = run("v_mov_b32 v2, 3\nv_mov_b32 v3, 5\n\
         v_mad_co_u64_u32 v[4:5], null, v2, v3, 0x80\nglobal_store_b32 v9, v4, s[4:5]");
    assert_eq!(x[0], 0x8f);
    // v_fma_f64 with 1.0: 2 · 3 + 1 = 7.
    let x = run(
        "v_mov_b32 v2, 0\nv_mov_b32 v3, 0x40000000\nv_mov_b32 v4, 0\n\
         v_mov_b32 v5, 0x40080000\nv_fma_f64 v[2:3], v[2:3], v[4:5], 1.0\n\
         global_store_b32 v9, v3, s[4:5]",
    );
    assert_eq!(x[0], 0x401c_0000);
}

/// The high dword of `line` on f64 sources v[2:3], v[4:5], v[6:7] (VCC
/// set), its result in v[10:11].
fn vop64(line: &str, a: u64, b: u64, c: u64) -> u32 {
    let mut body = String::from("s_mov_b32 vcc_lo, -1\n");
    for (r, v) in [(2, a), (4, b), (6, c)] {
        body += &format!(
            "v_mov_b32 v{r}, {:#x}\nv_mov_b32 v{}, {:#x}\n",
            v as u32,
            r + 1,
            (v >> 32) as u32
        );
    }
    run(&format!("{body}{line}\nglobal_store_b32 v9, v11, s[4:5]"))[0]
}

#[test]
fn div_fmas_f64_scales_before_it_rounds() {
    // The product overflows f64; scaled by 2^-128 it is in range.
    let line = "v_div_fmas_f64 v[10:11], v[2:3], v[4:5], v[6:7]";
    let hi = vop64(
        line,
        0x5d20_fd1a_94d2_eae3,
        0x6459_30cd_e766_30c8,
        0x37b4_d398_95f4_e86b,
    );
    assert_eq!(hi, 0x798a_bf4b);
}

#[test]
fn div_scale_and_fixup_f64_follow_the_f32_rules() {
    // 1 / 0: fixup gives +∞; scale of a zero denominator the default NaN.
    let fixup = "v_div_fixup_f64 v[10:11], v[2:3], v[4:5], v[6:7]";
    assert_eq!(vop64(fixup, 0, 0, 0x3ff0_0000_0000_0000), 0x7ff0_0000);
    let scale = "v_div_scale_f64 v[10:11], vcc_lo, v[2:3], v[4:5], v[6:7]";
    assert_eq!(vop64(scale, 0, 0, 0x3ff0_0000_0000_0000), 0xfff8_0000);
    // A tiny numerator (biased exponent <= 53): S0 scaled by 2^128.
    let x = 0x0010_0000_0000_0000;
    assert_eq!(vop64(scale, x, 0x3ff0_0000_0000_0000, x), 0x0810_0000);
}

#[test]
fn scratch_stores_and_loads_each_lanes_private_memory() {
    // Each lane stores its id + 100 at private offset 4 + 8 (SGPR plus
    // instruction offset) and loads it back through a VGPR offset.
    let x = run_with(
        "v_add_nc_u32 v1, 100, v0\ns_mov_b32 s6, 4\n\
         scratch_store_b32 off, v1, s6 offset:8\nv_mov_b32 v2, 12\n\
         scratch_load_b32 v3, v2, off\ns_wait_loadcnt 0\n\
         global_store_b32 v9, v3, s[4:5]",
        32,
        false,
        16,
    )
    .unwrap();
    assert_eq!(x, (100..132).collect::<Vec<u32>>());
}

#[test]
fn load_tr_b128_transposes_eight_lane_groups() {
    // Lane s's eight 16-bit elements are s << 8 | k at x[16 s ..]; after
    // the load lane l's dword d holds element l % 8 of lanes
    // 8 (l / 8) + 2d (low half) and + 1 (high half).
    let x = run_ipc(
        "v_lshlrev_b32 v1, 8, v0\nv_lshlrev_b32 v20, 4, v0\n\
         v_or_b32 v2, v1, 0x10000\nv_or_b32 v3, v1, 0x30002\n\
         v_or_b32 v4, v1, 0x50004\nv_or_b32 v5, v1, 0x70006\n\
         v_lshl_or_b32 v2, v0, 24, v2\nv_lshl_or_b32 v3, v0, 24, v3\n\
         v_lshl_or_b32 v4, v0, 24, v4\nv_lshl_or_b32 v5, v0, 24, v5\n\
         global_store_b128 v20, v[2:5], s[4:5]\ns_wait_storecnt 0\n\
         v_mov_b32 v21, s4\nv_mov_b32 v22, s5\n\
         v_add_co_u32 v21, vcc_lo, v21, v20\nv_add_co_ci_u32_e64 v22, null, 0, v22, vcc_lo\n\
         global_load_tr_b128 v[10:13], v[21:22], off\ns_wait_loadcnt 0\n\
         global_store_b128 v20, v[10:13], s[4:5] offset:512",
        256,
        false,
    )
    .unwrap();
    let elem = |s: u32, k: u32| s << 8 | k;
    for l in 0..32u32 {
        for d in 0..4u32 {
            let s = 8 * (l / 8) + 2 * d;
            let want = elem(s, l % 8) | elem(s + 1, l % 8) << 16;
            assert_eq!(
                x[128 + 4 * l as usize + d as usize],
                want,
                "lane {l} dword {d}"
            );
        }
    }
}

/// Counts the float atomics it sees and tags each result with `mark`.
struct Hook {
    calls: std::rc::Rc<std::cell::Cell<usize>>,
    mark: i64,
}

impl thin_emu::machine::AtomicHook for Hook {
    fn atomic(
        &mut self,
        op: &str,
        old: (&[u8], &[i64]),
        src: (&[u8], &[i64]),
        new: &[u8],
    ) -> Option<Vec<i64>> {
        assert_eq!(op, "add.f32");
        let f = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
        assert_eq!(f(old.0) + f(src.0), f(new));
        assert_eq!((old.1.len(), src.1.len()), (4, 4));
        self.calls.set(self.calls.get() + 1);
        Some(vec![self.mark; 4])
    }
}

#[test]
fn the_atomic_hook_sees_every_float_add_and_its_tags_win() {
    let t = thin_targets::get(thin_targets::default_name()).unwrap();
    let body = "v_mov_b32 v1, 1.0\nglobal_atomic_add_f32 v9, v1, s[4:5]\n\
                ds_store_b32 v9, v1\ns_wait_dscnt 0\nds_add_f32 v9, v1\ns_wait_dscnt 0\n\
                s_wait_storecnt 0";
    let text = format!("{HEAD}{body}\ns_endpgm\n");
    let program = thin_emu::read_program(&text, t).unwrap();
    let mut mem = Memory::default();
    let x = mem.alloc("x", 128, true, 0, Meta::default()).unwrap();
    let kb = mem
        .alloc("kernarg", 8, false, 0, Default::default())
        .unwrap();
    let base = mem.bufs[x].base;
    mem.bufs[kb].data[..8].copy_from_slice(&base.to_le_bytes());
    let calls = std::rc::Rc::new(std::cell::Cell::new(0));
    let mut machine = Machine::new(program, Facts::of(t), 64, 0, 256).unwrap();
    machine.atomic_hook = Some(Box::new(Hook {
        calls: calls.clone(),
        mark: -77,
    }));
    let mut c = Cluster::new(
        vec![machine],
        vec![vec![mem.bufs[kb].base]],
        (1, 1),
        1,
        Options::default(),
    );
    c.run(&mut mem, &mut thin_emu::Tables::default()).unwrap();
    // 32 global lanes and 32 LDS lanes.
    assert_eq!(calls.get(), 64);
    assert!((0..128).all(|o| mem.bufs[x].tags.get(o) == -77));
    assert_eq!(
        f32::from_le_bytes(mem.bufs[x].data[..4].try_into().unwrap()),
        1.0
    );
}

/// A hook that records the old tags it is shown (the default contract).
struct Seen {
    olds: std::rc::Rc<std::cell::RefCell<Vec<i64>>>,
}

impl thin_emu::machine::AtomicHook for Seen {
    fn atomic(
        &mut self,
        op: &str,
        old: (&[u8], &[i64]),
        _src: (&[u8], &[i64]),
        _new: &[u8],
    ) -> Option<Vec<i64>> {
        assert_eq!(op, "add.f32");
        self.olds.borrow_mut().push(old.1[0]);
        Some(vec![-55; 4])
    }
}

#[test]
fn a_default_atomic_hook_keeps_its_contract() {
    // integer atomics never reach it; lanes of one float add all see the word's tags from
    // before the instruction, its tags land after it; a returning add's old value is untagged
    let t = thin_targets::get(thin_targets::default_name()).unwrap();
    let body = "v_mov_b32 v1, 1.0\nv_mov_b32 v8, 0\nglobal_atomic_add_u32 v8, v1, s[4:5]\n\
                global_atomic_add_f32 v2, v8, v1, s[4:5] th:TH_ATOMIC_RETURN\n\
                s_wait_loadcnt 0\nglobal_store_b32 v9, v2, s[4:5] offset:64\ns_wait_storecnt 0";
    let text = format!("{HEAD}{body}\ns_endpgm\n");
    let program = thin_emu::read_program(&text, t).unwrap();
    let mut mem = Memory::default();
    let x = mem.alloc("x", 256, true, 0, Meta::default()).unwrap();
    let kb = mem
        .alloc("kernarg", 8, false, 0, Default::default())
        .unwrap();
    let base = mem.bufs[x].base;
    mem.bufs[kb].data[..8].copy_from_slice(&base.to_le_bytes());
    let before = mem.bufs[x].tags.get(0);
    let olds = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let mut machine = Machine::new(program, Facts::of(t), 64, 0, 256).unwrap();
    machine.atomic_hook = Some(Box::new(Seen { olds: olds.clone() }));
    let mut c = Cluster::new(
        vec![machine],
        vec![vec![mem.bufs[kb].base]],
        (1, 1),
        1,
        Options::default(),
    );
    c.run(&mut mem, &mut thin_emu::Tables::default()).unwrap();
    let olds = olds.borrow();
    assert_eq!(olds.len(), 32);
    assert!(olds.iter().all(|t| *t == before));
    assert_eq!(mem.bufs[x].tags.get(0), -55);
    // lane 1's returned old value (stored at 64 + 4): no tags
    assert_eq!(mem.bufs[x].tags.get(68), 0);
}

#[test]
fn lanes_storing_one_address_leave_the_highest_active_lanes_bytes_and_tags() {
    // x (32 dwords, its own memory tags) is read lane-wise into v1, then
    // lanes 0..23 store v1 to x[0]: lane 23's value and tags remain.
    let t = thin_targets::get(thin_targets::default_name()).unwrap();
    let body = "global_load_b32 v1, v9, s[4:5]\ns_wait_loadcnt 0\nv_mov_b32 v2, 0\n\
                s_mov_b32 exec_lo, 0xffffff\nglobal_store_b32 v2, v1, s[4:5]\ns_wait_storecnt 0";
    let text = format!("{HEAD}{body}\ns_endpgm\n");
    let program = thin_emu::read_program(&text, t).unwrap();
    let mut mem = Memory::default();
    let x = mem.alloc("x", 128, true, 0, Meta::default()).unwrap();
    for i in 0..32u32 {
        mem.bufs[x].data[4 * i as usize..4 * i as usize + 4]
            .copy_from_slice(&(100 + i).to_le_bytes());
    }
    let kb = mem
        .alloc("kernarg", 8, false, 0, Default::default())
        .unwrap();
    let base = mem.bufs[x].base;
    mem.bufs[kb].data[..8].copy_from_slice(&base.to_le_bytes());
    let machine = Machine::new(program, Facts::of(t), 64, 0, 256).unwrap();
    let mut c = Cluster::new(
        vec![machine],
        vec![vec![mem.bufs[kb].base]],
        (1, 1),
        1,
        Options::default(),
    );
    c.run(&mut mem, &mut thin_emu::Tables::default()).unwrap();
    assert_eq!(
        u32::from_le_bytes(mem.bufs[x].data[..4].try_into().unwrap()),
        123
    );
    for k in 0..4 {
        assert_eq!(
            mem.bufs[x].tags.get(k),
            thin_emu::tags::mem_tag(x, 23 * 4 + k)
        );
    }
}
