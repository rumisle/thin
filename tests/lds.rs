//! What two waves may do to each other through the LDS.

mod common;

use _core::flow::{graphs, Cfg};
use _core::table::{self, Flag};
use _core::{lds, ranges, waits};

const TWO: &str = "
    lanes 64
    region R 0 256
    region S 256 256
    region A 512 256
    region B 512 256
    let a b x y: v
    v_lshlrev_b32 a, 2, v0
    v_sub_nc_u32 b, 252, a
    v_mov_b32 x, 7
    ";

/// The findings, a line for each and one for each of its places.
fn found(text: &str) -> String {
    found_on("gfx1201", &format!("{}\n{}", TWO.trim(), text.trim()))
}

fn found_on(name: &str, text: &str) -> String {
    let mut f = common::read(table::target(name).expect("a target"), text);
    common::unplaced(&mut f);
    let given = graphs(&f).expect("labels");
    let placed = waits::place(&mut f, &given);
    assert_eq!(common::report(&placed), "");
    let proof = ranges::check(&f, &Cfg::new(&f, None).expect("labels"));
    assert_eq!(common::report(&proof.found), "");
    let graphs = graphs(&f).expect("labels");
    let (found, _) = lds::check(&f, &graphs, &proof).expect("labels");
    let report = common::report(&found);
    let lines = report.lines().filter(|l| !l.starts_with("help"));
    lines.collect::<Vec<_>>().join("\n")
}

fn refuse(text: &str, want: &str) {
    let want: Vec<&str> = want.trim().lines().map(str::trim).collect();
    assert_eq!(found(text), want.join("\n"));
}

fn accept(text: &str) {
    assert_eq!(found(text), "");
}

const BARRIER: &str = "s_wait_dscnt 0\n s_barrier_signal -1\n s_barrier_wait 0xffff\n";

#[test]
fn two_waves_race_without_a_barrier() {
    refuse(
        "ds_store_b32 a, x @R
         ds_load_b32 y, b @R",
        "
        lds-race: waves 0 and 1 may touch the same bytes of `R` with no barrier between
        11: wave 1 reads `R`
        10: wave 0 writes `R`
        note: bytes 0 to 128 of it",
    );
    accept(&format!(
        "ds_store_b32 a, x @R\n{BARRIER} ds_load_b32 y, b @R"
    ));
    // Its own bytes; one of the two regions.
    accept("ds_store_b32 a, x @R\n ds_load_b32 y, a @R");
    accept("ds_store_b32 a, x @R\n ds_load_b32 y, b offset:256 @S");
}

#[test]
fn a_claim_excuses_those_that_make_it_from_each_other() {
    let race = |text: &str| assert!(found(text).starts_with("lds-race"), "{text}");
    accept("ds_store_b32 a, x @R!why\n ds_load_b32 y, b @R!why");
    race("ds_store_b32 a, x @R!why\n ds_load_b32 y, b @R!other");
    race("ds_store_b32 a, x @R!why\n ds_load_b32 y, b @R");
    race("ds_store_b32 a, x @R\n ds_load_b32 y, b @R!why");
    // From itself, in another wave; not from who reads it before a barrier.
    accept("ds_store_b32 v9, x @R!why");
    let slots = |between: &str| {
        format!("ds_store_b32 v9, x @R!a slot each\n {between} ds_load_b32 y, b @R")
    };
    accept(&slots(BARRIER));
    race(&slots(""));
    let in_flight = found(&slots("s_barrier_signal -1\n s_barrier_wait 0xffff\n"));
    assert!(in_flight.starts_with("early-barrier"), "{in_flight}");
}

#[test]
fn an_op_races_with_itself_unless_it_is_atomic() {
    let first = "v_mov_b32 a, 0\n";
    refuse(
        &format!("{first} ds_store_b32 a, x @R"),
        "
        lds-race: waves 0 and 1 may touch the same bytes of `R` with no barrier between
        11: wave 1 writes `R`
        note: bytes 0 to 4 of it",
    );
    accept(&format!("{first} ds_add_u32 a, x @R"));
    accept(&format!(
        "{first} ds_add_u32 a, x @R\n ds_max_rtn_u32 y, a, x @R"
    ));
    assert!(
        found(&format!("{first} ds_add_u32 a, x @R\n ds_load_b32 y, a @R")).starts_with("lds-race")
    );
    accept(&format!("{first} ds_load_b32 y, a @R"));
    // One wave alone.
    accept(&format!(
        "{first} skip 2 s_cbranch_scc0 .L\n ds_store_b32 a, x @R\n .L:"
    ));
}

#[test]
fn a_region_counts_whole_where_the_address_is_not_known() {
    refuse(
        "ds_store_b32 v9, x @R\n",
        "
        lds-race: waves 0 and 1 may touch the same bytes of `R` with no barrier between
        10: wave 1 writes `R`
        note: bytes 0 to 256 of it",
    );
}

#[test]
fn a_loop_brings_its_end_and_its_start_together() {
    let text = |end: &str| {
        format!("ds_store_b32 a, x @R\n .L:\n {BARRIER} ds_load_b32 y, b @R\n {end} s_cmp_eq_u32 s9, 0\n s_cbranch_scc0 .L\n")
    };
    accept(&text(""));
    assert!(found(&text("ds_store_b32 a, x @R\n")).starts_with("lds-race"));
    accept(&text(&format!("{BARRIER} ds_store_b32 a, x @R\n")));
}

#[test]
fn a_barrier_does_not_wait_for_an_op_in_flight() {
    refuse(
        "ds_store_b32 a, x @R
         s_barrier_signal -1
         s_barrier_wait 0xffff
         ds_load_b32 y, b @R",
        "
        early-barrier: `R` may be in flight at this barrier
        12: lets the other waves go on
        10: issued here
        13: another wave may touch its bytes first, by `R`",
    );
}

#[test]
fn every_wave_comes_to_a_barrier() {
    let text =
        |condition: &str| format!("{condition}\n s_cbranch_scc0 .L\n {BARRIER} .L:\n {BARRIER}");
    accept(&text("s_cmp_eq_u32 s9, 0"));
    let own = "v_readfirstlane_b32 s9, v0\n s_cmp_eq_u32 s9, 0";
    refuse(
        &text(own),
        "
        uneven-barrier: some waves may not come to this barrier when the others do
        15: waits for every wave of the workgroup
        12: the waves may part here",
    );
    accept(&text(&own.replace('\n', "\n uniform s9\n")));
    // What is written where the waves are apart differs after.
    let apart = format!("{own}\n s_cbranch_scc0 .M\n s_mov_b32 s8, 1\n .M:\n s_cmp_eq_u32 s8, 0");
    assert!(found(&text(&apart)).starts_with("uneven-barrier"));
    // A trip more for some.
    let trips = format!(".L:\n {BARRIER} {own}\n s_cbranch_scc0 .L\n {BARRIER}");
    assert!(found(&trips).starts_with("uneven-barrier"));
    // No barrier waits for a wave that has ended.
    accept(&format!("{own}\n s_cbranch_scc0 .L\n {BARRIER} .L:"));
    // The way apart ends before it.
    accept(&format!("{own}\n s_cbranch_scc0 .L\n .L:\n {BARRIER}"));
}

#[test]
fn a_read_of_a_union_wants_its_own_region_s_store() {
    let at = "offset:512";
    refuse(
        &format!(
            "ds_store_b32 a, x {at} @A\n ds_store_b32 a, x {at} @B\n ds_load_b32 y, a {at} @A"
        ),
        "
        union-overwritten: `A` is read where its bytes may hold `B`
        12: reads `A`
        11: `B` is stored over it
        note: `A` and `B` share bytes",
    );
    // One of its own reaches it past the branch: the emulator sees the rest.
    accept(&format!(
        "ds_store_b32 a, x {at} @B\n s_cmp_eq_u32 s9, 0\n s_cbranch_scc0 .L
         ds_store_b32 a, x {at} @A\n .L:\n ds_load_b32 y, a {at} @A"
    ));
    accept(&format!(
        ".L:\n ds_store_b32 a, x {at} @A\n ds_load_b32 y, a {at} @A\n {BARRIER}
         ds_store_b32 a, x {at} @B\n ds_load_b32 y, a {at} @B\n {BARRIER}
         s_cmp_eq_u32 s9, 0\n s_cbranch_scc0 .L"
    ));
}

#[test]
fn an_access_names_its_region() {
    refuse(
        "ds_load_b32 y, a",
        "
        bare-address: `ds_load_b32` names no region of the kernel's LDS
        10: what it touches is not known",
    );
}

#[test]
fn a_field_of_each_row_is_apart_from_the_others() {
    // Which of two rows is not known, but no word of one is another's.
    let text = |other: u32| {
        format!(
            "
        let row: s
        let at: v
        s_and_b32 row, s9, 1
        s_lshl_b32 row, row, 4
        v_mov_b32 at, row
        skip 2 s_cbranch_scc0 .L
        ds_store_b32 at, x offset:4 @R
        .L:
        ds_load_b32 y, at offset:{other} @R"
        )
    };
    accept(&text(8));
    assert!(found(&text(4)).starts_with("lds-race"));
    assert!(found(&text(20)).starts_with("lds-race"));
}

/// Where a lane's `4 * id` is in `a`, and a load from memory puts its data there or in all of `R`.
const CDNA: &str = "
    lanes 128
    region R 0 1024
    region S 1024 512
    region A 1536 512
    region B 1536 512
    let a b x y: v
    v_lshlrev_b32 a, 2, v0
    v_mov_b32 x, 7
    s_mov_b32 m0, 0
    ";
const COPY: &str = "global_load_lds_dword x, s[4:5]";

/// What is said of one wave's ops, a line for each but the notes.
fn alone(name: &str, text: &str) -> String {
    let text = text.replace("COPY", COPY);
    let wave = "skip 2 s_cbranch_scc0 .Lend";
    let said = found_on(name, &format!("{}\n{wave}\n{text}\n.Lend:", CDNA.trim()));
    let lines = said.lines().filter(|l| !l.starts_with("note"));
    lines.collect::<Vec<_>>().join("\n")
}

#[test]
fn a_wave_waits_for_its_own_op_on_another_counter() {
    let copies = [
        "global_load_lds_dword x, s[4:5] @R",
        "buffer_load_ubyte x, s[8:11], 0 offen:1 lds:1 @R",
    ];
    let others = [
        "ds_read_b32 y, a @R",
        "ds_write_b32 a, x @R",
        "ds_add_u32 a, x @R",
    ];
    for name in ["gfx942", "gfx950"] {
        let waits = |[first, then]: [&str; 2], [right, wrong]: [&str; 2]| {
            for wait in ["".into(), format!("s_waitcnt {wrong}:0")] {
                let said = alone(name, &format!("{first}\n{wait}\n{then}"));
                assert!(said.starts_with("missing-wait"), "{first}, {then}: {said}");
            }
            let text = format!("{first}\n s_waitcnt {right}:0\n{then}");
            assert_eq!(alone(name, &text), "", "{text}");
        };
        for (copy, other) in copies.iter().flat_map(|c| others.map(|o| (c, o))) {
            waits([copy, other], ["vmcnt", "lgkmcnt"]);
            waits([other, copy], ["lgkmcnt", "vmcnt"]);
        }
        // On one counter each is done after the one before it.
        assert_eq!(alone(name, &copies.join("\n")), "");
        assert_eq!(alone(name, &others.join("\n")), "");
    }
}

#[test]
fn what_a_wave_does_to_itself_is_told_once_for_each_wait() {
    let copies = "COPY @R\n COPY offset:256 @R";
    let reads = "ds_read_b32 y, a @R\n s_waitcnt lgkmcnt:0\n ds_read_b32 y, a offset:256 @R";
    let want = "missing-wait: `ds_read_b32` reads `R` while this wave may still be writing it
        13: reads `R`
        11: writes `R`";
    let want: Vec<&str> = want.lines().map(str::trim).collect();
    let said = alone("gfx942", &format!("{copies}\n{reads}"));
    assert_eq!(said, want.join("\n"));
    assert_eq!(alone("gfx942", &format!("{copies}\n wait R\n{reads}")), "");
    // The first copy has landed, and the second is not read.
    let one = format!("{copies}\n s_waitcnt vmcnt:1\n ds_read_b32 y, a @R");
    assert_eq!(alone("gfx942", &one), "");
}

#[test]
fn a_wave_need_not_wait_for_what_is_elsewhere() {
    let clean = |text: &str| assert_eq!(alone("gfx942", text), "", "{text}");
    clean("COPY @R\n ds_read_b32 y, a offset:1024 @S");
    clean("COPY @R\n ds_read_b32 y, a offset:256 @R");
    clean("COPY @R!why\n ds_read_b32 y, v9 @R!why");
    // Only the other wave reads.
    clean("COPY @R\n skip 1 s_cbranch_scc0 .L\n ds_read_b32 y, a @R\n .L:");
    // Nobody knows where, so anywhere in the region.
    let said = |text: &str| assert!(alone("gfx942", text).starts_with("missing-wait"), "{text}");
    said("COPY @R\n ds_read_b32 y, v9 @R");
    said("s_mov_b32 m0, s9\n COPY @R\n ds_read_b32 y, a offset:512 @R");
    said("s_mov_b32 m0, 0x600\n COPY @A\n ds_write_b32 a, x offset:1536 @B");
}

#[test]
fn a_wave_waits_for_what_the_trip_before_left() {
    let text = |wait: &str| {
        format!(
            "{wait}\n .L: conservative\n {wait}\n ds_read_b32 y, a @R\n s_waitcnt lgkmcnt:0
             COPY @R\n s_cmp_eq_u32 s9, 0\n s_cbranch_scc0 .L"
        )
    };
    let said = alone("gfx950", &text(""));
    assert!(said.contains("16: writes `R`, a trip earlier"), "{said}");
    assert_eq!(said.matches("missing-wait").count(), 1, "{said}");
    assert_eq!(alone("gfx950", &text("s_waitcnt vmcnt:0")), "");
}

#[test]
fn on_gfx1201_one_counter_has_all_that_touches_the_lds() {
    let counters = |name: &str| {
        let t = table::target(name).expect("a target");
        let lds = t.offered().filter(|op| op.is(Flag::Lds));
        std::collections::BTreeSet::from_iter(lds.map(|op| op.counter)).len()
    };
    assert_eq!(["gfx1201", "gfx942", "gfx950"].map(counters), [1, 2, 2]);
}
