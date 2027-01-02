//! The fields an instruction has beside its operands.

use std::fmt;

macro_rules! names {
    ($($field:ident $name:literal,)*) => {
        /// A field's name. The tables of every target have these and no other.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[allow(missing_docs)]
        pub enum FieldName {
            $($field,)*
        }

        impl FieldName {
            const ALL: &'static [FieldName] = &[$(FieldName::$field,)*];

            /// As the assembler writes it.
            pub const fn text(self) -> &'static str {
                match self {
                    $(FieldName::$field => $name,)*
                }
            }
        }
    };
}

names! {
    Abid "abid",
    BankMask "bank_mask",
    Bitop3 "bitop3",
    Blgp "blgp",
    BoundCtrl "bound_ctrl",
    ByteSel "byte_sel",
    Cbsz "cbsz",
    Clamp "clamp",
    DepctrHoldCnt "depctr_hold_cnt",
    DepctrSaSdst "depctr_sa_sdst",
    DepctrVaSdst "depctr_va_sdst",
    DepctrVaSsrc "depctr_va_ssrc",
    DepctrVaVcc "depctr_va_vcc",
    DepctrVaVdst "depctr_va_vdst",
    DepctrVmVsrc "depctr_vm_vsrc",
    Dpp "dpp",
    Dpp8 "dpp8",
    DstSel "dst_sel",
    DstUnused "dst_unused",
    Expcnt "expcnt",
    Fi "fi",
    Glc "glc",
    Idxen "idxen",
    IndexKey "index_key",
    Lds "lds",
    Lgkmcnt "lgkmcnt",
    Neg "neg",
    NegHi "neg_hi",
    NegLo "neg_lo",
    Nt "nt",
    Offen "offen",
    Offset "offset",
    Offset0 "offset0",
    Offset1 "offset1",
    Omod "omod",
    OpSel "op_sel",
    OpSelHi "op_sel_hi",
    RowMask "row_mask",
    Sc0 "sc0",
    Sc1 "sc1",
    Scope "scope",
    Sext "sext",
    Src0Sel "src0_sel",
    Src1Sel "src1_sel",
    Th "th",
    Vmcnt "vmcnt",
}

impl FieldName {
    /// The field that the assembler writes so.
    pub fn of(text: &str) -> Option<FieldName> {
        Self::ALL.iter().copied().find(|name| name.text() == text)
    }
}

impl fmt::Display for FieldName {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.pad(self.text())
    }
}
