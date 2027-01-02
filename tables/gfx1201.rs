//! Written by tools/tables.py.

use super::super::{Calc::*, Flag::*, Holds::*, Mark::*, Num::*, Source::*, Unit::*, TOP};
use super::super::FieldName as F;
use super::*;

const EXEC: Range<Cell> = 126..127;
const MASK: Range<Cell> = 106..107;
const M0: Range<Cell> = 125..126;
const SCC: Range<Cell> = 253..254;

static DS_0: Class = class(8, 0xd8000000, 18, 0, &[], &[]);
static DS_1: Class = class(8, 0xd8000000, 18, 0, &[at(Vector, 56, 8)], &[bits(F::Offset, Unsigned, 0, 16)]);
static DS_1A: Class = class(8, 0xd8000000, 18, 0, &[at(Vector, 40, 8)], &[bits(F::Offset, Unsigned, 0, 16)]);
static DS_2: Class = class(8, 0xd8000000, 18, 0, &[at(Vector, 32, 8), at(Vector, 40, 8)], &[bits(F::Offset, Unsigned, 0, 16)]);
static DS_2A: Class = class(8, 0xd8000000, 18, 0, &[at(Vector, 56, 8), at(Vector, 32, 8)], &[bits(F::Offset0, Unsigned, 0, 8), bits(F::Offset1, Unsigned, 8, 8)]);
static DS_2B: Class = class(8, 0xd8000000, 18, 0, &[at(Vector, 56, 8), at(Vector, 32, 8)], &[bits(F::Offset, Unsigned, 0, 16)]);
static DS_3: Class = class(8, 0xd8000000, 18, 0, &[at(Vector, 56, 8), at(Vector, 32, 8), at(Vector, 40, 8)], &[bits(F::Offset, Unsigned, 0, 16)]);
static DS_3A: Class = class(8, 0xd8000000, 18, 0, &[at(Vector, 32, 8), at(Vector, 40, 8), at(Vector, 48, 8)], &[bits(F::Offset, Unsigned, 0, 16)]);
static DS_3B: Class = class(8, 0xd8000000, 18, 0, &[at(Vector, 32, 8), at(Vector, 40, 8), at(Vector, 48, 8)], &[bits(F::Offset0, Unsigned, 0, 8), bits(F::Offset1, Unsigned, 8, 8)]);
static DS_4: Class = class(8, 0xd8000000, 18, 0, &[at(Vector, 56, 8), at(Vector, 32, 8), at(Vector, 40, 8), at(Vector, 48, 8)], &[bits(F::Offset, Unsigned, 0, 16)]);
static DS_4A: Class = class(8, 0xd8000000, 18, 0, &[at(Vector, 56, 8), at(Vector, 32, 8), at(Vector, 40, 8), at(Vector, 48, 8)], &[bits(F::Offset0, Unsigned, 0, 8), bits(F::Offset1, Unsigned, 8, 8)]);
static SMEM_0: Class = class(8, 0xf4000000, 13, 0, &[], &[]);
static SMEM_3: Class = class(8, 0xf8000000f4000000, 13, 0, &[at(Unsigned, 6, 7), at(Scalar, 0, 6).unit(2), at(Signed, 32, 24)], &[bits(F::Th, TH_LOAD, 23, 2), bits(F::Scope, SCOPE, 21, 2)]);
static SMEM_3A: Class = class(8, 0xf8000000f4000000, 13, 0, &[at(Unsigned, 6, 7), at(Scalar, 0, 6).unit(2), at(Scalar, 57, 7)], &[bits(F::Th, TH_LOAD, 23, 2), bits(F::Scope, SCOPE, 21, 2), bits(F::Offset, Signed, 32, 24)]);
static SMEM_3B: Class = class(8, 0xf8000000f4000000, 13, 0, &[at(Scalar, 6, 7), at(Scalar, 0, 6).unit(2), at(Signed, 32, 24)], &[bits(F::Th, TH_LOAD, 23, 2), bits(F::Scope, SCOPE, 21, 2)]);
static SMEM_3C: Class = class(8, 0xf8000000f4000000, 13, 0, &[at(Scalar, 6, 7), at(Scalar, 0, 6).unit(2), at(Scalar, 57, 7)], &[bits(F::Th, TH_LOAD, 23, 2), bits(F::Scope, SCOPE, 21, 2), bits(F::Offset, Signed, 32, 24)]);
static SMEM_3D: Class = class(8, 0xf8000000f4000000, 13, 0, &[at(Signed, 32, 24), at(Scalar, 57, 7), at(Unsigned, 6, 5)], &[bits(F::Th, TH_LOAD, 23, 2), bits(F::Scope, SCOPE, 21, 2)]);
static SMEM_4: Class = class(8, 0xf8000000f4000000, 13, 0, &[at(Scalar, 0, 6).unit(2), at(Signed, 32, 24), at(Scalar, 57, 7), at(Unsigned, 6, 5)], &[bits(F::Th, TH_LOAD, 23, 2), bits(F::Scope, SCOPE, 21, 2)]);
static SOP1_1: Class = class(4, 0xbe800000, 8, 0, &[at(Scalar, 0, 8)], &[]).literal();
static SOP1_1A: Class = class(4, 0xbe800000, 8, 0, &[at(Scalar, 16, 7)], &[]).literal();
static SOP1_2: Class = class(4, 0xbe800000, 8, 0, &[at(Scalar, 16, 7), at(Scalar, 0, 8)], &[]).literal();
static SOP1_2A: Class = class(4, 0xbe800000, 8, 0, &[at(Scalar, 16, 7), at(Unsigned, 0, 8)], &[]).literal();
static SOP2_3: Class = class(4, 0x80000000, 23, 0, &[at(Scalar, 16, 7), at(Scalar, 0, 8), at(Scalar, 8, 8)], &[]).literal();
static SOP2_LIT_4: Class = class(8, 0x80000000, 23, 0, &[at(Scalar, 16, 7), at(Scalar, 0, 8), at(Scalar, 8, 8), at(Either, 32, 32)], &[]);
static SOP2_LIT_4A: Class = class(8, 0x80000000, 23, 0, &[at(Scalar, 16, 7), at(Scalar, 0, 8), at(Either, 32, 32), at(Scalar, 8, 8)], &[]);
static SOPC_2: Class = class(4, 0xbf000000, 16, 0, &[at(Scalar, 0, 8), at(Scalar, 8, 8)], &[]).literal();
static SOPK_1: Class = class(4, 0xb0000000, 23, 0, &[at(Either, 0, 16)], &[]).literal();
static SOPK_2: Class = class(4, 0xb0000000, 23, 0, &[at(Scalar, 16, 7), at(Either, 0, 16)], &[]).literal();
static SOPK_2A: Class = class(4, 0xb0000000, 23, 0, &[at(Scalar, 16, 7), at(Signed, 0, 16)], &[]).literal();
static SOPK_2B: Class = class(4, 0xb0000000, 23, 0, &[at(Either, 0, 16), at(Scalar, 16, 7)], &[]).literal();
static SOPK_LIT_2: Class = class(8, 0xb0000000, 23, 0, &[at(Either, 0, 16), at(Either, 32, 32)], &[]);
static SOPP_0: Class = class(4, 0xbf800000, 16, 0, &[], &[]);
static SOPP_0A: Class = class(4, 0xbf80ff9f, 16, 0, &[], &[bits(F::DepctrSaSdst, Count, 0, 1), bits(F::DepctrVaVcc, Count, 1, 1), bits(F::DepctrVmVsrc, Count, 2, 3), bits(F::DepctrHoldCnt, Count, 7, 1), bits(F::DepctrVaSsrc, Count, 8, 1), bits(F::DepctrVaSdst, Count, 9, 3), bits(F::DepctrVaVdst, Count, 12, 4)]).free(0x60);
static SOPP_0B: Class = class(4, 0xbf80fff7, 16, 0, &[], &[bits(F::Expcnt, Count, 0, 3), bits(F::Lgkmcnt, Count, 4, 6), bits(F::Vmcnt, Count, 10, 6)]);
static SOPP_1: Class = class(4, 0xbf800000, 16, 0, &[at(Unsigned, 0, 16)], &[]);
static SOPP_1A: Class = class(4, 0xbf800000, 16, 0, &[at(Signed, 0, 16)], &[]);
static VBUFFER_4: Class = class(12, 0x800000c400007c, 14, 0, &[at(Vector, 32, 8), at(Vector, 64, 8), at(Scalar, 41, 9), at(Scalar, 0, 7)], &[bits(F::Offen, Flag, 62, 1), bits(F::Idxen, Flag, 63, 1), bits(F::Offset, Unsigned, 72, 23), bits(F::Th, TH_ATOMIC, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VBUFFER_4A: Class = class(12, 0x800000c400007c, 14, 0, &[at(Vector, 32, 8), at(Vector, 64, 8), at(Scalar, 41, 9), at(Scalar, 0, 7)], &[bits(F::Offen, Flag, 62, 1), bits(F::Idxen, Flag, 63, 1), bits(F::Offset, Unsigned, 72, 23), bits(F::Th, TH_RETURN, 52, 3).must(), bits(F::Scope, SCOPE, 50, 2)]);
static VBUFFER_4B: Class = class(12, 0x800000c400007c, 14, 0, &[at(Vector, 32, 8), at(Vector, 64, 8), at(Scalar, 41, 9), at(Scalar, 0, 7)], &[bits(F::Offen, Flag, 62, 1), bits(F::Idxen, Flag, 63, 1), bits(F::Offset, Unsigned, 72, 23), bits(F::Th, TH_LOAD, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VBUFFER_4C: Class = class(12, 0x800000c400007c, 14, 0, &[at(Vector, 32, 8), at(Vector, 64, 8), at(Scalar, 41, 9), at(Scalar, 0, 7)], &[bits(F::Offen, Flag, 62, 1), bits(F::Idxen, Flag, 63, 1), bits(F::Offset, Unsigned, 72, 23), bits(F::Th, TH_STORE, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VFLAT_2: Class = class(12, 0xec00007c, 14, 0, &[at(Vector, 64, 8), at(Vector, 55, 8)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_ATOMIC, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VFLAT_2A: Class = class(12, 0xec00007c, 14, 0, &[at(Vector, 32, 8), at(Vector, 64, 8)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_LOAD, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VFLAT_2B: Class = class(12, 0xec00007c, 14, 0, &[at(Vector, 64, 8), at(Vector, 55, 8)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_STORE, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VFLAT_3: Class = class(12, 0xec00007c, 14, 0, &[at(Vector, 32, 8), at(Vector, 64, 8), at(Vector, 55, 8)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_RETURN, 52, 3).must(), bits(F::Scope, SCOPE, 50, 2)]);
static VGLOBAL_0: Class = class(12, 0xee00007c, 14, 0, &[], &[bits(F::Th, TH_LOAD, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VGLOBAL_0A: Class = class(12, 0xee00007c, 14, 0, &[], &[bits(F::Scope, SCOPE, 50, 2)]);
static VGLOBAL_2: Class = class(12, 0xee00007c, 14, 0, &[at(Vector, 32, 8), at(Scalar, 0, 7)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_LOAD, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VGLOBAL_2A: Class = class(12, 0xee00007c, 14, 0, &[at(Vector, 55, 8), at(Scalar, 0, 7)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_STORE, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VGLOBAL_3: Class = class(12, 0xee00007c, 14, 0, &[at(Vector, 64, 8), at(Vector, 55, 8), at(Scalar, 0, 7)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_ATOMIC, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VGLOBAL_3A: Class = class(12, 0xee00007c, 14, 0, &[at(Vector, 32, 8), at(Vector, 64, 8), at(Scalar, 0, 7)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_LOAD, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VGLOBAL_3B: Class = class(12, 0xee00007c, 14, 0, &[at(Vector, 64, 8), at(Vector, 55, 8), at(Scalar, 0, 7)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_STORE, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VGLOBAL_4: Class = class(12, 0xee00007c, 14, 0, &[at(Vector, 32, 8), at(Vector, 64, 8), at(Vector, 55, 8), at(Scalar, 0, 7)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_RETURN, 52, 3).must(), bits(F::Scope, SCOPE, 50, 2)]);
static VOP1_0: Class = class(4, 0x7e000000, 9, 2, &[], &[]).literal().half();
static VOP1_2: Class = class(4, 0x7e000000, 9, 2, &[at(Vector, 17, 8), at(Source, 0, 9)], &[]).literal().half();
static VOP1_DPP16_2: Class = class(8, 0xff0000007e0000fa, 9, 2, &[at(Vector, 17, 8), at(Vector, 32, 8)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOP1_DPP16_2A: Class = class(8, 0xff0000007e0000fa, 9, 2, &[at(Vector, 17, 8), at(Vector, 32, 8).mark(Neg, 52).mark(Abs, 53)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOP1_DPP8_2: Class = class(8, 0x7e0000ea, 9, 2, &[at(Vector, 17, 8), at(Vector, 32, 8)], &[bits(F::Dpp8, Eights, 40, 24).must(), pieces(F::Fi, On, &[(NOT, 1)]).must()]).half();
static VOP1_DPP8_2A: Class = class(8, 0x7e0000e9, 9, 2, &[at(Vector, 17, 8), at(Vector, 32, 8)], &[bits(F::Dpp8, Eights, 40, 24).must()]).half();
static VOP1_SDST_2: Class = class(4, 0x7e000000, 9, 2, &[at(Scalar, 17, 8), at(Source, 0, 9)], &[]).literal().half();
static VOP2_3: Class = class(4, 0x0, 25, 2, &[at(Vector, 17, 8), at(Source, 0, 9), at(Vector, 9, 8)], &[]).literal().half();
static VOP2_3A: Class = class(4, 0x0, 25, 1, &[at(Vector, 17, 8), at(Source, 0, 9), at(Vector, 9, 8)], &[]).literal().half();
static VOP2_4: Class = class(4, 0x0, 25, 2, &[at(Vector, 17, 8), at(Source, 0, 9), at(Vector, 9, 8), VCC], &[]).literal().half();
static VOP2_5: Class = class(4, 0x0, 25, 2, &[at(Vector, 17, 8), VCC, at(Source, 0, 9), at(Vector, 9, 8), VCC], &[]).literal().half();
static VOP2_DPP16_3: Class = class(8, 0xff000000000000fa, 25, 2, &[at(Vector, 17, 8), at(Vector, 32, 8).mark(Neg, 52).mark(Abs, 53), at(Vector, 9, 8).mark(Neg, 54).mark(Abs, 55)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOP2_DPP16_3A: Class = class(8, 0xff000000000000fa, 25, 2, &[at(Vector, 17, 8), at(Vector, 32, 8), at(Vector, 9, 8)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOP2_DPP16_3B: Class = class(8, 0xff000000000000fa, 25, 2, &[at(Vector, 17, 8), at(Vector, 32, 8).mark(Neg, 52).mark(Abs, 53), at(Vector, 9, 8)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOP2_DPP16_4: Class = class(8, 0xff000000000000fa, 25, 2, &[at(Vector, 17, 8), at(Vector, 32, 8).mark(Neg, 52).mark(Abs, 53), at(Vector, 9, 8).mark(Neg, 54).mark(Abs, 55), VCC], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOP2_DPP16_5: Class = class(8, 0xff000000000000fa, 25, 2, &[at(Vector, 17, 8), VCC, at(Vector, 32, 8), at(Vector, 9, 8), VCC], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOP2_DPP8_3: Class = class(8, 0xea, 25, 2, &[at(Vector, 17, 8), at(Vector, 32, 8), at(Vector, 9, 8)], &[bits(F::Dpp8, Eights, 40, 24).must(), pieces(F::Fi, On, &[(NOT, 1)]).must()]).half();
static VOP2_DPP8_3A: Class = class(8, 0xe9, 25, 2, &[at(Vector, 17, 8), at(Vector, 32, 8), at(Vector, 9, 8)], &[bits(F::Dpp8, Eights, 40, 24).must()]).half();
static VOP2_DPP8_4: Class = class(8, 0xea, 25, 2, &[at(Vector, 17, 8), at(Vector, 32, 8), at(Vector, 9, 8), VCC], &[bits(F::Dpp8, Eights, 40, 24).must(), pieces(F::Fi, On, &[(NOT, 1)]).must()]).half();
static VOP2_DPP8_4A: Class = class(8, 0xe9, 25, 2, &[at(Vector, 17, 8), at(Vector, 32, 8), at(Vector, 9, 8), VCC], &[bits(F::Dpp8, Eights, 40, 24).must()]).half();
static VOP2_DPP8_5: Class = class(8, 0xea, 25, 2, &[at(Vector, 17, 8), VCC, at(Vector, 32, 8), at(Vector, 9, 8), VCC], &[bits(F::Dpp8, Eights, 40, 24).must(), pieces(F::Fi, On, &[(NOT, 1)]).must()]).half();
static VOP2_DPP8_5A: Class = class(8, 0xe9, 25, 2, &[at(Vector, 17, 8), VCC, at(Vector, 32, 8), at(Vector, 9, 8), VCC], &[bits(F::Dpp8, Eights, 40, 24).must()]).half();
static VOP2_LIT_4: Class = class(8, 0x0, 25, 2, &[at(Vector, 17, 8), at(Source, 0, 9), at(Vector, 9, 8), at(Either, 32, 32)], &[]).half();
static VOP2_LIT_4A: Class = class(8, 0x0, 25, 2, &[at(Vector, 17, 8), at(Source, 0, 9), at(Either, 32, 32), at(Vector, 9, 8)], &[]).half();
static VOP3P_3: Class = class(8, 0x18000000cc004000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1)]), pieces(F::OpSelHi, List, &[(59, 1), (60, 1)]), pieces(F::NegLo, List, &[(61, 1), (62, 1)]), pieces(F::NegHi, List, &[(8, 1), (9, 1)]), bits(F::Clamp, Flag, 15, 1)]).literal().free(0x7fc000000000000);
static VOP3P_4: Class = class(8, 0x18000000cc004000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1)]), pieces(F::OpSelHi, List, &[(59, 1), (60, 1), (14, 1)]), pieces(F::NegLo, List, &[(61, 1), (62, 1), (63, 1)]), pieces(F::NegHi, List, &[(8, 1), (9, 1), (10, 1)]), bits(F::Clamp, Flag, 15, 1)]).literal();
static VOP3P_4A: Class = class(8, 0x18000000cc004000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::NegLo, List, &[(ZERO, 1), (ZERO, 1), (63, 1)]), pieces(F::NegHi, List, &[(ZERO, 1), (ZERO, 1), (10, 1)])]).literal();
static VOP3P_4B: Class = class(8, 0x18000000cc004000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::NegLo, List, &[(61, 1), (62, 1), (63, 1)]), pieces(F::NegHi, List, &[(8, 1), (9, 1), (10, 1)]), bits(F::Clamp, Flag, 15, 1)]).literal();
static VOP3P_4C: Class = class(8, 0xcc000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1)]), pieces(F::OpSelHi, List, &[(59, 1), (60, 1), (14, 1)]), bits(F::Clamp, Flag, 15, 1)]).literal();
static VOP3P_4D: Class = class(8, 0x18000000cc004000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::NegLo, List, &[(61, 1), (62, 1), (ZERO, 1)]), pieces(F::NegHi, List, &[(8, 1), (9, 1), (ZERO, 1)]), bits(F::IndexKey, Unsigned, 11, 1)]).literal();
static VOP3P_4E: Class = class(8, 0x18000000cc004000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::IndexKey, Unsigned, 11, 1)]).literal();
static VOP3P_4F: Class = class(8, 0x18000000cc004000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::NegLo, List, &[(61, 1), (62, 1), (ZERO, 1)]), bits(F::IndexKey, Unsigned, 11, 1), bits(F::Clamp, Flag, 15, 1)]).literal();
static VOP3P_4G: Class = class(8, 0x18000000cc004000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::NegLo, List, &[(61, 1), (62, 1), (ZERO, 1)]), bits(F::Clamp, Flag, 15, 1)]).literal();
static VOP3P_4H: Class = class(8, 0x18000000cc004000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::NegLo, List, &[(61, 1), (62, 1), (63, 1)]), pieces(F::NegHi, List, &[(8, 1), (9, 1), (10, 1)])]).literal();
static VOP3P_DPP16_4: Class = class(12, 0xff000000180000facc004000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1)]), pieces(F::OpSelHi, List, &[(59, 1), (60, 1), (14, 1)]), pieces(F::NegLo, List, &[(61, 1), (62, 1), (63, 1)]), pieces(F::NegHi, List, &[(8, 1), (9, 1), (10, 1)]), bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]);
static VOP3P_DPP16_4A: Class = class(12, 0xff000000000000facc000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1)]), pieces(F::OpSelHi, List, &[(59, 1), (60, 1), (14, 1)]), bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]);
static VOP3P_DPP8_4: Class = class(12, 0x180000eacc004000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1)]), pieces(F::OpSelHi, List, &[(59, 1), (60, 1), (14, 1)]), pieces(F::NegLo, List, &[(61, 1), (62, 1), (63, 1)]), pieces(F::NegHi, List, &[(8, 1), (9, 1), (10, 1)]), bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3P_DPP8_4A: Class = class(12, 0x180000e9cc004000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1)]), pieces(F::OpSelHi, List, &[(59, 1), (60, 1), (14, 1)]), pieces(F::NegLo, List, &[(61, 1), (62, 1), (63, 1)]), pieces(F::NegHi, List, &[(8, 1), (9, 1), (10, 1)]), bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must()]);
static VOP3P_DPP8_4B: Class = class(12, 0xeacc000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1)]), pieces(F::OpSelHi, List, &[(59, 1), (60, 1), (14, 1)]), bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3P_DPP8_4C: Class = class(12, 0xe9cc000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1)]), pieces(F::OpSelHi, List, &[(59, 1), (60, 1), (14, 1)]), bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must()]);
static VOP3SD_4: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Scalar, 8, 7), at(Source, 32, 9), at(Source, 41, 9)], &[bits(F::Clamp, Flag, 15, 1)]).literal().free(0x7fc000000000000);
static VOP3SD_5: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Scalar, 8, 7), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1)]).literal();
static VOP3SD_5A: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Scalar, 8, 7), at(Source, 32, 9).mark(Neg, 61), at(Source, 41, 9).mark(Neg, 62), at(Source, 50, 9).mark(Neg, 63)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2)]).literal();
static VOP3SD_DPP16_4: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Scalar, 8, 7), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3SD_DPP16_5: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Scalar, 8, 7), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]);
static VOP3SD_DPP8_4: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Scalar, 8, 7), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3SD_DPP8_4A: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Scalar, 8, 7), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3SD_DPP8_5: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Scalar, 8, 7), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3SD_DPP8_5A: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Scalar, 8, 7), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]);
static VOP3_0: Class = class(8, 0xd4000000, 16, 2, &[], &[]).literal().free(0x7fffe0000000000);
static VOP3_2: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9)], &[]).literal().free(0x7fffe0000000000);
static VOP3_2A: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_2B: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2)]).literal().free(0x7fffe0000000000);
static VOP3_2C: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), pieces(F::OpSel, List, &[(ZERO, 1), (14, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_2D: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_2E: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9)], &[pieces(F::ByteSel, Unsigned, &[(12, 1), (11, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_2F: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), pieces(F::OpSel, List, &[(11, 1), (ZERO, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_2G: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2)]).literal().free(0x7fffe0000000000);
static VOP3_2H: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1)]).literal().free(0x7fffe0000000000);
static VOP3_2I: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_2J: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9)], &[pieces(F::OpSel, List, &[(11, 1), (ZERO, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_2K: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8)], &[pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_2L: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8)], &[]).literal().free(0x7fffe0000000000);
static VOP3_2M: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9)], &[pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_2N: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9)], &[pieces(F::OpSel, List, &[(ZERO, 1), (14, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_3: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), pieces(F::OpSel, List, &[(11, 1), (12, 1), (14, 1)])]).literal().free(0x7fc000000000000);
static VOP3_3A: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2)]).literal().free(0x7fc000000000000);
static VOP3_3B: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9)], &[bits(F::Clamp, Flag, 15, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (14, 1)])]).literal().free(0x7fc000000000000);
static VOP3_3C: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9)], &[bits(F::Clamp, Flag, 15, 1)]).literal().free(0x7fc000000000000);
static VOP3_3D: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (14, 1)])]).literal().free(0x7fc000000000000);
static VOP3_3E: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9)], &[]).literal().free(0x7fc000000000000);
static VOP3_3F: Class = class(8, 0xd4000000, 16, 1, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9)], &[]).literal().free(0x7fc000000000000);
static VOP3_3G: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9)], &[pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (14, 1)])]).literal().free(0x7fc000000000000);
static VOP3_3H: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1)]).literal().free(0x7fc000000000000);
static VOP3_3I: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)])]).literal().free(0x7fc000000000000);
static VOP3_3J: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2)]).literal().free(0x7fc000000000000);
static VOP3_4: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[]).literal();
static VOP3_4A: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (13, 1), (ZERO, 1)])]).literal();
static VOP3_4B: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1), (14, 1)])]).literal();
static VOP3_4C: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9)], &[]).literal();
static VOP3_4D: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2)]).literal();
static VOP3_4E: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1)]).literal();
static VOP3_4F: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1), (14, 1)])]).literal();
static VOP3_4G: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9).mark(Neg, 61), at(Source, 41, 9).mark(Neg, 62), at(Source, 50, 9).mark(Neg, 63)], &[pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (13, 1), (14, 1)])]).literal();
static VOP3_4H: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1), (14, 1)])]).literal();
static VOP3_4I: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1), (ZERO, 1)])]).literal();
static VOP3_4J: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1)]).literal();
static VOP3_4K: Class = class(8, 0xd4000000, 16, 2, &[at(Vector, 0, 8), at(Source, 32, 9), at(Source, 41, 9), at(Source, 50, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1)])]).literal();
static VOP3_DPP16_2: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fffe0000000000);
static VOP3_DPP16_2A: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP16_2B: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fffe0000000000);
static VOP3_DPP16_2C: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(ZERO, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP16_2D: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP16_2E: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[pieces(F::ByteSel, Unsigned, &[(12, 1), (11, 1)]), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fffe0000000000);
static VOP3_DPP16_2F: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (ZERO, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP16_2G: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fffe0000000000);
static VOP3_DPP16_2H: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fffe0000000000);
static VOP3_DPP16_2I: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP16_2J: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (ZERO, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP16_2K: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP16_2L: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(ZERO, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP16_3: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (14, 1)])]).free(0x7fc000000000000);
static VOP3_DPP16_3A: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_DPP16_3B: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (14, 1)]), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_DPP16_3C: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_DPP16_3D: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)])]).free(0x7fc000000000000);
static VOP3_DPP16_3E: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_DPP16_3F: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (14, 1)])]).free(0x7fc000000000000);
static VOP3_DPP16_3G: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_DPP16_3H: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_DPP16_4: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]);
static VOP3_DPP16_4A: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (13, 1), (ZERO, 1)])]);
static VOP3_DPP16_4B: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1), (14, 1)])]);
static VOP3_DPP16_4C: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]);
static VOP3_DPP16_4D: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]);
static VOP3_DPP16_4E: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1), (14, 1)])]);
static VOP3_DPP16_4F: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61), at(Source, 41, 9).mark(Neg, 62), at(Source, 50, 9).mark(Neg, 63)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (13, 1), (14, 1)])]);
static VOP3_DPP16_4G: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1), (14, 1)])]);
static VOP3_DPP16_4H: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1), (ZERO, 1)])]);
static VOP3_DPP16_4I: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]);
static VOP3_DPP16_4J: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]);
static VOP3_DPP8_2: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2A: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2B: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2C: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP8_2D: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2E: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2F: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(ZERO, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2G: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(ZERO, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP8_2H: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2I: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP8_2J: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[pieces(F::ByteSel, Unsigned, &[(12, 1), (11, 1)]), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2K: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[pieces(F::ByteSel, Unsigned, &[(12, 1), (11, 1)]), bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2L: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (ZERO, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2M: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (ZERO, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP8_2N: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2O: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2P: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2Q: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2R: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2S: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP8_2T: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (ZERO, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2U: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (ZERO, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP8_2V: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2W: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP8_2X: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(ZERO, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fffe0000000000);
static VOP3_DPP8_2Y: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(ZERO, 1), (14, 1)])]).free(0x7fffe0000000000);
static VOP3_DPP8_3: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3A: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (14, 1)])]).free(0x7fc000000000000);
static VOP3_DPP8_3B: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3C: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3D: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (14, 1)]), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3E: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (14, 1)]), bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3F: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3G: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3H: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3I: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)])]).free(0x7fc000000000000);
static VOP3_DPP8_3J: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3K: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3L: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3M: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (14, 1)])]).free(0x7fc000000000000);
static VOP3_DPP8_3N: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3O: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3P: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_DPP8_3Q: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_DPP8_4: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4A: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]);
static VOP3_DPP8_4B: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (13, 1), (ZERO, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4C: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (13, 1), (ZERO, 1)])]);
static VOP3_DPP8_4D: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4E: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1), (14, 1)])]);
static VOP3_DPP8_4F: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4G: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must()]);
static VOP3_DPP8_4H: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4I: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must()]);
static VOP3_DPP8_4J: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4K: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9).mark(Neg, 63).mark(Abs, 10)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1), (14, 1)])]);
static VOP3_DPP8_4L: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61), at(Source, 41, 9).mark(Neg, 62), at(Source, 50, 9).mark(Neg, 63)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (13, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4M: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61), at(Source, 41, 9).mark(Neg, 62), at(Source, 50, 9).mark(Neg, 63)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(ZERO, 1), (ZERO, 1), (13, 1), (14, 1)])]);
static VOP3_DPP8_4N: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1), (14, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4O: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (13, 1), (14, 1)])]);
static VOP3_DPP8_4P: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1), (ZERO, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4Q: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1), (ZERO, 1)])]);
static VOP3_DPP8_4R: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4S: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8), at(Source, 41, 9), at(Source, 50, 9)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Dpp8, Eights, 72, 24).must()]);
static VOP3_DPP8_4T: Class = class(12, 0xead4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]);
static VOP3_DPP8_4U: Class = class(12, 0xe9d4000000, 16, 2, &[at(Vector, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9), at(Source, 50, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]);
static VOP3_SDST_2: Class = class(8, 0xd400007e, 16, 2, &[at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1)])]).literal().free(0x7fc000000000000);
static VOP3_SDST_2A: Class = class(8, 0xd400007e, 16, 2, &[at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[]).literal().free(0x7fc000000000000);
static VOP3_SDST_2B: Class = class(8, 0xd400007e, 16, 2, &[at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[]).literal().free(0x7fc000000000000);
static VOP3_SDST_2C: Class = class(8, 0xd400007e, 16, 2, &[at(Source, 32, 9), at(Source, 41, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1)])]).literal().free(0x7fc000000000000);
static VOP3_SDST_2D: Class = class(8, 0xd400007e, 16, 2, &[at(Source, 32, 9), at(Source, 41, 9)], &[]).literal().free(0x7fc000000000000);
static VOP3_SDST_2E: Class = class(8, 0xd4000000, 16, 2, &[at(Scalar, 0, 8), at(Source, 32, 9)], &[]).literal().free(0x7fffe0000000000);
static VOP3_SDST_2F: Class = class(8, 0xd4000000, 16, 2, &[at(Scalar, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2), pieces(F::OpSel, List, &[(11, 1), (ZERO, 1)])]).literal().free(0x7fffe0000000000);
static VOP3_SDST_2G: Class = class(8, 0xd4000000, 16, 2, &[at(Scalar, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8)], &[bits(F::Clamp, Flag, 15, 1), bits(F::Omod, OMOD, 59, 2)]).literal().free(0x7fffe0000000000);
static VOP3_SDST_3: Class = class(8, 0xd4000000, 16, 2, &[at(Scalar, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)])]).literal().free(0x7fc000000000000);
static VOP3_SDST_3A: Class = class(8, 0xd4000000, 16, 2, &[at(Scalar, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[]).literal().free(0x7fc000000000000);
static VOP3_SDST_3B: Class = class(8, 0xd4000000, 16, 2, &[at(Scalar, 0, 8), at(Source, 32, 9).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[]).literal().free(0x7fc000000000000);
static VOP3_SDST_3C: Class = class(8, 0xd4000000, 16, 2, &[at(Scalar, 0, 8), at(Source, 32, 9), at(Source, 41, 9)], &[pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)])]).literal().free(0x7fc000000000000);
static VOP3_SDST_3D: Class = class(8, 0xd4000000, 16, 2, &[at(Scalar, 0, 8), at(Source, 32, 9), at(Source, 41, 9)], &[]).literal().free(0x7fc000000000000);
static VOP3_SDST_DPP16_2: Class = class(12, 0xff000000000000fad400007e, 16, 2, &[at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1)])]).free(0x7fc000000000000);
static VOP3_SDST_DPP16_2A: Class = class(12, 0xff000000000000fad400007e, 16, 2, &[at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_SDST_DPP16_2B: Class = class(12, 0xff000000000000fad400007e, 16, 2, &[at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_SDST_DPP16_2C: Class = class(12, 0xff000000000000fad400007e, 16, 2, &[at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1)])]).free(0x7fc000000000000);
static VOP3_SDST_DPP16_2D: Class = class(12, 0xff000000000000fad400007e, 16, 2, &[at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_SDST_DPP16_3: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)])]).free(0x7fc000000000000);
static VOP3_SDST_DPP16_3A: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_SDST_DPP16_3B: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_SDST_DPP16_3C: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)])]).free(0x7fc000000000000);
static VOP3_SDST_DPP16_3D: Class = class(12, 0xff000000000000fad4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp, DPP_RDNA4, 72, 9).must(), bits(F::RowMask, Hex, 92, 4), bits(F::BankMask, Hex, 88, 4), bits(F::BoundCtrl, On, 83, 1), bits(F::Fi, On, 82, 1)]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_2: Class = class(12, 0xead400007e, 16, 2, &[at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_2A: Class = class(12, 0xe9d400007e, 16, 2, &[at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1)])]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_2B: Class = class(12, 0xead400007e, 16, 2, &[at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_2C: Class = class(12, 0xe9d400007e, 16, 2, &[at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_2D: Class = class(12, 0xead400007e, 16, 2, &[at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_2E: Class = class(12, 0xe9d400007e, 16, 2, &[at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_2F: Class = class(12, 0xead400007e, 16, 2, &[at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_2G: Class = class(12, 0xe9d400007e, 16, 2, &[at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1)])]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_2H: Class = class(12, 0xead400007e, 16, 2, &[at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_2I: Class = class(12, 0xe9d400007e, 16, 2, &[at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_3: Class = class(12, 0xead4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_3A: Class = class(12, 0xe9d4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)])]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_3B: Class = class(12, 0xead4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_3C: Class = class(12, 0xe9d4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_3D: Class = class(12, 0xead4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_3E: Class = class(12, 0xe9d4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8).mark(Neg, 61).mark(Abs, 8), at(Source, 41, 9).mark(Neg, 62).mark(Abs, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_3F: Class = class(12, 0xead4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)]), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_3G: Class = class(12, 0xe9d4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::OpSel, List, &[(11, 1), (12, 1), (ZERO, 1)])]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_3H: Class = class(12, 0xead4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must(), pieces(F::Fi, On, &[(NOT | 32, 1)]).must()]).free(0x7fc000000000000);
static VOP3_SDST_DPP8_3I: Class = class(12, 0xe9d4000000, 16, 2, &[at(Scalar, 0, 8), at(Vector, 64, 8), at(Source, 41, 9)], &[bits(F::Dpp8, Eights, 72, 24).must()]).free(0x7fc000000000000);
static VOPC_2: Class = class(4, 0x7c000000, 17, 2, &[at(Source, 0, 9), at(Vector, 9, 8)], &[]).literal().half();
static VOPC_3: Class = class(4, 0x7c000000, 17, 2, &[VCC, at(Source, 0, 9), at(Vector, 9, 8)], &[]).literal().half();
static VOPC_DPP16_2: Class = class(8, 0xff0000007c0000fa, 17, 2, &[at(Vector, 32, 8).mark(Neg, 52).mark(Abs, 53), at(Vector, 9, 8).mark(Neg, 54).mark(Abs, 55)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOPC_DPP16_2A: Class = class(8, 0xff0000007c0000fa, 17, 2, &[at(Vector, 32, 8).mark(Neg, 52).mark(Abs, 53), at(Vector, 9, 8)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOPC_DPP16_2B: Class = class(8, 0xff0000007c0000fa, 17, 2, &[at(Vector, 32, 8), at(Vector, 9, 8)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOPC_DPP16_3: Class = class(8, 0xff0000007c0000fa, 17, 2, &[VCC, at(Vector, 32, 8).mark(Neg, 52).mark(Abs, 53), at(Vector, 9, 8).mark(Neg, 54).mark(Abs, 55)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOPC_DPP16_3A: Class = class(8, 0xff0000007c0000fa, 17, 2, &[VCC, at(Vector, 32, 8).mark(Neg, 52).mark(Abs, 53), at(Vector, 9, 8)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOPC_DPP16_3B: Class = class(8, 0xff0000007c0000fa, 17, 2, &[VCC, at(Vector, 32, 8), at(Vector, 9, 8)], &[bits(F::Dpp, DPP_RDNA4, 40, 9).must(), bits(F::RowMask, Hex, 60, 4), bits(F::BankMask, Hex, 56, 4), bits(F::BoundCtrl, On, 51, 1), bits(F::Fi, On, 50, 1)]).half();
static VOPC_DPP8_2: Class = class(8, 0x7c0000ea, 17, 2, &[at(Vector, 32, 8), at(Vector, 9, 8)], &[bits(F::Dpp8, Eights, 40, 24).must(), pieces(F::Fi, On, &[(NOT, 1)]).must()]).half();
static VOPC_DPP8_2A: Class = class(8, 0x7c0000e9, 17, 2, &[at(Vector, 32, 8), at(Vector, 9, 8)], &[bits(F::Dpp8, Eights, 40, 24).must()]).half();
static VOPC_DPP8_3: Class = class(8, 0x7c0000ea, 17, 2, &[VCC, at(Vector, 32, 8), at(Vector, 9, 8)], &[bits(F::Dpp8, Eights, 40, 24).must(), pieces(F::Fi, On, &[(NOT, 1)]).must()]).half();
static VOPC_DPP8_3A: Class = class(8, 0x7c0000e9, 17, 2, &[VCC, at(Vector, 32, 8), at(Vector, 9, 8)], &[bits(F::Dpp8, Eights, 40, 24).must()]).half();
static VOPD_X_2: Class = class(8, 0xc8000000, 22, 2, &[at(Vector, 56, 8), at(Source, 0, 9)], &[]).literal().dual(Dual::X).free(0xffffff003e0000);
static VOPD_X_3: Class = class(8, 0xc8000000, 22, 2, &[at(Vector, 56, 8), at(Source, 0, 9), at(Vector, 9, 8)], &[]).literal().dual(Dual::X).free(0xffffff003e0000);
static VOPD_X_4: Class = class(8, 0xc8000000, 22, 2, &[at(Vector, 56, 8), at(Source, 0, 9), at(Vector, 9, 8), VCC], &[]).literal().dual(Dual::X).free(0xffffff003e0000);
static VOPD_X_LIT_4: Class = class(12, 0xc8000000, 22, 2, &[at(Vector, 56, 8), at(Source, 0, 9), at(Vector, 9, 8), at(Either, 64, 32)], &[]).dual(Dual::X).free(0xffffff003e0000);
static VOPD_X_LIT_4A: Class = class(12, 0xc8000000, 22, 2, &[at(Vector, 56, 8), at(Source, 0, 9), at(Either, 64, 32), at(Vector, 9, 8)], &[]).dual(Dual::X).free(0xffffff003e0000);
static VOPD_Y_2: Class = class(8, 0xc8000000, 17, 2, &[operand(Vector, &[(NOT | 56, 1), (49, 7)]), at(Source, 32, 9)], &[]).literal().dual(Dual::Y).free(0xff00000003c1ffff);
static VOPD_Y_3: Class = class(8, 0xc8000000, 17, 2, &[operand(Vector, &[(NOT | 56, 1), (49, 7)]), at(Source, 32, 9), at(Vector, 41, 8)], &[]).literal().dual(Dual::Y).free(0xff00000003c1ffff);
static VOPD_Y_4: Class = class(8, 0xc8000000, 17, 2, &[operand(Vector, &[(NOT | 56, 1), (49, 7)]), at(Source, 32, 9), at(Vector, 41, 8), VCC], &[]).literal().dual(Dual::Y).free(0xff00000003c1ffff);
static VOPD_Y_LIT_4: Class = class(12, 0xc8000000, 17, 2, &[operand(Vector, &[(NOT | 56, 1), (49, 7)]), at(Source, 32, 9), at(Vector, 41, 8), at(Either, 64, 32)], &[]).dual(Dual::Y).free(0xff00000003c1ffff);
static VOPD_Y_LIT_4A: Class = class(12, 0xc8000000, 17, 2, &[operand(Vector, &[(NOT | 56, 1), (49, 7)]), at(Source, 32, 9), at(Either, 64, 32), at(Vector, 41, 8)], &[]).dual(Dual::Y).free(0xff00000003c1ffff);
static VSCRATCH_3: Class = class(12, 0xed00007c, 14, 0, &[at(Vector, 32, 8), at(Vector, 64, 8).mark(Given, 49), at(Scalar, 0, 7)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_LOAD, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static VSCRATCH_3A: Class = class(12, 0xed00007c, 14, 0, &[at(Vector, 64, 8).mark(Given, 49), at(Vector, 55, 8), at(Scalar, 0, 7)], &[bits(F::Offset, Signed, 72, 24), bits(F::Th, TH_STORE, 52, 3), bits(F::Scope, SCOPE, 50, 2)]);
static RF16SCK_RF16SCK: &[Slot] = &[r(Float, 16, "sck"), r(Float, 16, "sck")];
static RF16VNM_RF16VNM: &[Slot] = &[r(Float, 16, "vnm"), r(Float, 16, "vnm")];
static RF16VNM_RF16VSCNM: &[Slot] = &[r(Float, 16, "vnm"), r(Float, 16, "vscnm")];
static RF16VNM_RI16VNM: &[Slot] = &[r(Float, 16, "vnm"), r(Int, 16, "vnm")];
static RF16VNM_RI16VSCNM: &[Slot] = &[r(Float, 16, "vnm"), r(Int, 16, "vscnm")];
static RF16VSCKNM_RF16VSCKNM: &[Slot] = &[r(Float, 16, "vscknm"), r(Float, 16, "vscknm")];
static RF16VSCKNM_RI16VSCKNM: &[Slot] = &[r(Float, 16, "vscknm"), r(Int, 16, "vscknm")];
static RF32SCK_RF32SCK: &[Slot] = &[r(Float, 32, "sck"), r(Float, 32, "sck")];
static RF32VNM_RF32VNM: &[Slot] = &[r(Float, 32, "vnm"), r(Float, 32, "vnm")];
static RF32VNM_RF32VSCNM: &[Slot] = &[r(Float, 32, "vnm"), r(Float, 32, "vscnm")];
static RF32VNM_RI32V: &[Slot] = &[r(Float, 32, "vnm"), r(Int, 32, "v")];
static RF32VNM_RI32VSC: &[Slot] = &[r(Float, 32, "vnm"), r(Int, 32, "vsc")];
static RF32VSCKNM_RF32VSCKNM: &[Slot] = &[r(Float, 32, "vscknm"), r(Float, 32, "vscknm")];
static RF32VSCKNM_RI32VSCK: &[Slot] = &[r(Float, 32, "vscknm"), r(Int, 32, "vsck")];
static RF64VSCKNM_RF64VSCKNM: &[Slot] = &[r(Float, 64, "vscknm"), r(Float, 64, "vscknm")];
static RF64VSCKNM_RI32VSCK: &[Slot] = &[r(Float, 64, "vscknm"), r(Int, 32, "vsck")];
static RI128S_RI32I_RI32SZ_RI32I: &[Slot] = &[r(Int, 128, "s"), r(Int, 32, "i"), r(Int, 32, "sz"), r(Int, 32, "i")];
static RI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[r(Int, 128, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static RI16I: &[Slot] = &[r(Int, 16, "i")];
static RI16L: &[Slot] = &[r(Int, 16, "l")];
static RI16VSCK_RI16VSCK: &[Slot] = &[r(Int, 16, "vsck"), r(Int, 16, "vsck")];
static RI16V_RI16V: &[Slot] = &[r(Int, 16, "v"), r(Int, 16, "v")];
static RI16V_RI16VSC: &[Slot] = &[r(Int, 16, "v"), r(Int, 16, "vsc")];
static RI320C: &[Slot] = &[r(Int, 32, "0c")];
static RI32I_RI32SZ_RI32I: &[Slot] = &[r(Int, 32, "i"), r(Int, 32, "sz"), r(Int, 32, "i")];
static RI32SCK: &[Slot] = &[r(Int, 32, "sck")];
static RI32SCK_RI32SCK: &[Slot] = &[r(Int, 32, "sck"), r(Int, 32, "sck")];
static RI32V: &[Slot] = &[r(Int, 32, "v")];
static RI32VO_RI1024V_RI32SO: &[Slot] = &[r(Int, 32, "vo"), r(Int, 1024, "v"), r(Int, 32, "so")];
static RI32VO_RI128V_RI32SO: &[Slot] = &[r(Int, 32, "vo"), r(Int, 128, "v"), r(Int, 32, "so")];
static RI32VO_RI32V_RI32SO: &[Slot] = &[r(Int, 32, "vo"), r(Int, 32, "v"), r(Int, 32, "so")];
static RI32VO_RI64V_RI32SO: &[Slot] = &[r(Int, 32, "vo"), r(Int, 64, "v"), r(Int, 32, "so")];
static RI32VO_RI96V_RI32SO: &[Slot] = &[r(Int, 32, "vo"), r(Int, 96, "v"), r(Int, 32, "so")];
static RI32VSCK_RI32VSCK: &[Slot] = &[r(Int, 32, "vsck"), r(Int, 32, "vsck")];
static RI32V_RF32V: &[Slot] = &[r(Int, 32, "v"), r(Float, 32, "v")];
static RI32V_RF64V: &[Slot] = &[r(Int, 32, "v"), r(Float, 64, "v")];
static RI32V_RI128V: &[Slot] = &[r(Int, 32, "v"), r(Int, 128, "v")];
static RI32V_RI16V: &[Slot] = &[r(Int, 32, "v"), r(Int, 16, "v")];
static RI32V_RI32V: &[Slot] = &[r(Int, 32, "v"), r(Int, 32, "v")];
static RI32V_RI32VSC: &[Slot] = &[r(Int, 32, "v"), r(Int, 32, "vsc")];
static RI32V_RI32V_RI32V: &[Slot] = &[r(Int, 32, "v"), r(Int, 32, "v"), r(Int, 32, "v")];
static RI32V_RI64SO: &[Slot] = &[r(Int, 32, "v"), r(Int, 64, "so")];
static RI32V_RI64V: &[Slot] = &[r(Int, 32, "v"), r(Int, 64, "v")];
static RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[r(Int, 32, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static RI32V_RI64V_RI64V: &[Slot] = &[r(Int, 32, "v"), r(Int, 64, "v"), r(Int, 64, "v")];
static RI32V_RI8V: &[Slot] = &[r(Int, 32, "v"), r(Int, 8, "v")];
static RI32V_RI96V: &[Slot] = &[r(Int, 32, "v"), r(Int, 96, "v")];
static RI32V_RP32V: &[Slot] = &[r(Int, 32, "v"), r(Packed, 32, "v")];
static RI32V_RS64V: &[Slot] = &[r(Int, 32, "v"), r(SignExtended, 64, "v")];
static RI64S: &[Slot] = &[r(Int, 64, "s")];
static RI64SCK_RI32SCK: &[Slot] = &[r(Int, 64, "sck"), r(Int, 32, "sck")];
static RI64SCK_RI64SCK: &[Slot] = &[r(Int, 64, "sck"), r(Int, 64, "sck")];
static RI64S_RI32I_RI32SZ_RI32I: &[Slot] = &[r(Int, 64, "s"), r(Int, 32, "i"), r(Int, 32, "sz"), r(Int, 32, "i")];
static RI64V2_RI1024V_RI64SO: &[Slot] = &[r(Int, 64, "v").by(By::Base(2)), r(Int, 1024, "v"), r(Int, 64, "so")];
static RI64V2_RI128V_RI64SO: &[Slot] = &[r(Int, 64, "v").by(By::Base(2)), r(Int, 128, "v"), r(Int, 64, "so")];
static RI64V2_RI32V_RI64SO: &[Slot] = &[r(Int, 64, "v").by(By::Base(2)), r(Int, 32, "v"), r(Int, 64, "so")];
static RI64V2_RI64V_RI64SO: &[Slot] = &[r(Int, 64, "v").by(By::Base(2)), r(Int, 64, "v"), r(Int, 64, "so")];
static RI64V2_RI96V_RI64SO: &[Slot] = &[r(Int, 64, "v").by(By::Base(2)), r(Int, 96, "v"), r(Int, 64, "so")];
static RI64VSCK_RI64VSCK: &[Slot] = &[r(Int, 64, "vsck"), r(Int, 64, "vsck")];
static RI64V_RI128V: &[Slot] = &[r(Int, 64, "v"), r(Int, 128, "v")];
static RI64V_RI32V: &[Slot] = &[r(Int, 64, "v"), r(Int, 32, "v")];
static RI64V_RI64V: &[Slot] = &[r(Int, 64, "v"), r(Int, 64, "v")];
static RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[r(Int, 64, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static RI64V_RI96V: &[Slot] = &[r(Int, 64, "v"), r(Int, 96, "v")];
static RI8I_RI128S_RI32SI: &[Slot] = &[r(Int, 8, "i"), r(Int, 128, "s"), r(Int, 32, "si")];
static RI8I_RI64S_RI32SI: &[Slot] = &[r(Int, 8, "i"), r(Int, 64, "s"), r(Int, 32, "si")];
static RI96V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[r(Int, 96, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static RS64VSCK_RS64VSCK: &[Slot] = &[r(SignExtended, 64, "vsck"), r(SignExtended, 64, "vsck")];
static RWF16S_RF16SCK_RF16SCK: &[Slot] = &[rw(Float, 16, "s"), r(Float, 16, "sck"), r(Float, 16, "sck")];
static RWF16V_RF16VNM_RF16VNM: &[Slot] = &[rw(Float, 16, "v"), r(Float, 16, "vnm"), r(Float, 16, "vnm")];
static RWF16V_RF16VNM_RF16VSCNM: &[Slot] = &[rw(Float, 16, "v"), r(Float, 16, "vnm"), r(Float, 16, "vscnm")];
static RWF16V_RF16VSCKNM_RF16VSCKNM: &[Slot] = &[rw(Float, 16, "v"), r(Float, 16, "vscknm"), r(Float, 16, "vscknm")];
static RWF32S_RF32SCK_RF32SCK: &[Slot] = &[rw(Float, 32, "s"), r(Float, 32, "sck"), r(Float, 32, "sck")];
static RWF32V_RF32VNM_RF32VNM: &[Slot] = &[rw(Float, 32, "v"), r(Float, 32, "vnm"), r(Float, 32, "vnm")];
static RWF32V_RF32VNM_RF32VSCNM: &[Slot] = &[rw(Float, 32, "v"), r(Float, 32, "vnm"), r(Float, 32, "vscnm")];
static RWF32V_RF32VSCKNM_RF32VNM: &[Slot] = &[rw(Float, 32, "v"), r(Float, 32, "vscknm"), r(Float, 32, "vnm")];
static RWF32V_RF32VSCKNM_RF32VSCKNM: &[Slot] = &[rw(Float, 32, "v"), r(Float, 32, "vscknm"), r(Float, 32, "vscknm")];
static RWF32V_RP32VSCKN_RP32VN: &[Slot] = &[rw(Float, 32, "v"), r(Packed, 32, "vsckn"), r(Packed, 32, "vn")];
static RWI128V_RI128V_RI256V_RI32V: &[Slot] = &[rw(Int, 128, "v"), r(Int, 128, "v"), r(Int, 256, "v"), r(Int, 32, "v")];
static RWI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[rw(Int, 128, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static RWI16V_RWI16V: &[Slot] = &[rw(Int, 16, "v"), rw(Int, 16, "v")];
static RWI256V_RI128V_RI256V_RI32V: &[Slot] = &[rw(Int, 256, "v"), r(Int, 128, "v"), r(Int, 256, "v"), r(Int, 32, "v")];
static RWI256V_RI32V_RI64V_RI32V: &[Slot] = &[rw(Int, 256, "v"), r(Int, 32, "v"), r(Int, 64, "v"), r(Int, 32, "v")];
static RWI256V_RI64V_RI128V_RI32V: &[Slot] = &[rw(Int, 256, "v"), r(Int, 64, "v"), r(Int, 128, "v"), r(Int, 32, "v")];
static RWI32S_RI16I: &[Slot] = &[rw(Int, 32, "s"), r(Int, 16, "i")];
static RWI32S_RI32SCK: &[Slot] = &[rw(Int, 32, "s"), r(Int, 32, "sck")];
static RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[rw(Int, 32, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static RWI32V_RWI32V: &[Slot] = &[rw(Int, 32, "v"), rw(Int, 32, "v")];
static RWI64S_RI32SCK: &[Slot] = &[rw(Int, 64, "s"), r(Int, 32, "sck")];
static RWI64S_RI64SCK: &[Slot] = &[rw(Int, 64, "s"), r(Int, 64, "sck")];
static RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[rw(Int, 64, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static RWP32V_RP32VSNM_RP32VNM: &[Slot] = &[rw(Packed, 32, "v"), r(Packed, 32, "vsnm"), r(Packed, 32, "vnm")];
static WF16S_RF16SCK: &[Slot] = &[w(Float, 16, "s"), r(Float, 16, "sck")];
static WF16S_RF16SCK_RF16SCK: &[Slot] = &[w(Float, 16, "s"), r(Float, 16, "sck"), r(Float, 16, "sck")];
static WF16S_RF32SCK: &[Slot] = &[w(Float, 16, "s"), r(Float, 32, "sck")];
static WF16S_RF32SCK_RF32SCK: &[Slot] = &[w(Float, 16, "s"), r(Float, 32, "sck"), r(Float, 32, "sck")];
static WF16V_RF16VNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vnm")];
static WF16V_RF16VNM_RF16VNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vnm"), r(Float, 16, "vnm")];
static WF16V_RF16VNM_RF16VSCNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vnm"), r(Float, 16, "vscnm")];
static WF16V_RF16VNM_RF16VSCNM_RF16VSCNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vnm"), r(Float, 16, "vscnm"), r(Float, 16, "vscnm")];
static WF16V_RF16VNM_RI16V: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vnm"), r(Int, 16, "v")];
static WF16V_RF16VNM_RI16VSCNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vnm"), r(Int, 16, "vscnm")];
static WF16V_RF16VSCKNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vscknm")];
static WF16V_RF16VSCKNM_RF16K_RF16VNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vscknm"), r(Float, 16, "k"), r(Float, 16, "vnm")];
static WF16V_RF16VSCKNM_RF16VNM_RF16K: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vscknm"), r(Float, 16, "vnm"), r(Float, 16, "k")];
static WF16V_RF16VSCKNM_RF16VSCKNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vscknm"), r(Float, 16, "vscknm")];
static WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vscknm"), r(Float, 16, "vscknm"), r(Float, 16, "vscknm")];
static WF16V_RF16VSCKNM_RI16VSCKNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 16, "vscknm"), r(Int, 16, "vscknm")];
static WF16V_RF32VNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 32, "vnm")];
static WF16V_RF32VSCKNM: &[Slot] = &[w(Float, 16, "v"), r(Float, 32, "vscknm")];
static WF16V_RI16V: &[Slot] = &[w(Float, 16, "v"), r(Int, 16, "v")];
static WF16V_RI16VSCK: &[Slot] = &[w(Float, 16, "v"), r(Int, 16, "vsck")];
static WF16V_RP32VN_RP32VSCN_RF16VSCN: &[Slot] = &[w(Float, 16, "v"), r(Packed, 32, "vn"), r(Packed, 32, "vscn"), r(Float, 16, "vscn")];
static WF16V_RP32VSCKN_RP32VSCKN_RF16VSCKN: &[Slot] = &[w(Float, 16, "v"), r(Packed, 32, "vsckn"), r(Packed, 32, "vsckn"), r(Float, 16, "vsckn")];
static WF32S_RF16SCK: &[Slot] = &[w(Float, 32, "s"), r(Float, 16, "sck")];
static WF32S_RF16VNM_RF16VNM: &[Slot] = &[w(Float, 32, "s"), r(Float, 16, "vnm"), r(Float, 16, "vnm")];
static WF32S_RF16VNM_RI16VNM: &[Slot] = &[w(Float, 32, "s"), r(Float, 16, "vnm"), r(Int, 16, "vnm")];
static WF32S_RF32SCK: &[Slot] = &[w(Float, 32, "s"), r(Float, 32, "sck")];
static WF32S_RF32SCKNM: &[Slot] = &[w(Float, 32, "s"), r(Float, 32, "scknm")];
static WF32S_RF32SCK_RF32SCK: &[Slot] = &[w(Float, 32, "s"), r(Float, 32, "sck"), r(Float, 32, "sck")];
static WF32S_RF32SCK_RF32SCK_RI32K: &[Slot] = &[w(Float, 32, "s"), r(Float, 32, "sck"), r(Float, 32, "sck"), r(Int, 32, "k")];
static WF32S_RF32SCK_RI32K_RF32SCK: &[Slot] = &[w(Float, 32, "s"), r(Float, 32, "sck"), r(Int, 32, "k"), r(Float, 32, "sck")];
static WF32S_RF32VNM_RF32VNM: &[Slot] = &[w(Float, 32, "s"), r(Float, 32, "vnm"), r(Float, 32, "vnm")];
static WF32S_RF32VNM_RI32V: &[Slot] = &[w(Float, 32, "s"), r(Float, 32, "vnm"), r(Int, 32, "v")];
static WF32S_RI32SCK: &[Slot] = &[w(Float, 32, "s"), r(Int, 32, "sck")];
static WF32V_RF16VNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 16, "vnm")];
static WF32V_RF16VSCKNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 16, "vscknm")];
static WF32V_RF32VNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vnm")];
static WF32V_RF32VNM_RF32VNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vnm"), r(Float, 32, "vnm")];
static WF32V_RF32VNM_RF32VSCNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vnm"), r(Float, 32, "vscnm")];
static WF32V_RF32VNM_RF32VSCNM_RF32VSCNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vnm"), r(Float, 32, "vscnm"), r(Float, 32, "vscnm")];
static WF32V_RF32VNM_RI32VSC: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vnm"), r(Int, 32, "vsc")];
static WF32V_RF32VSCKNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vscknm")];
static WF32V_RF32VSCKNM_RF32K_RF32VNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vscknm"), r(Float, 32, "k"), r(Float, 32, "vnm")];
static WF32V_RF32VSCKNM_RF32VNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vscknm"), r(Float, 32, "vnm")];
static WF32V_RF32VSCKNM_RF32VNM_RF32K: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vscknm"), r(Float, 32, "vnm"), r(Float, 32, "k")];
static WF32V_RF32VSCKNM_RF32VSCKNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vscknm"), r(Float, 32, "vscknm")];
static WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vscknm"), r(Float, 32, "vscknm"), r(Float, 32, "vscknm")];
static WF32V_RF32VSCKNM_RI32VSCK: &[Slot] = &[w(Float, 32, "v"), r(Float, 32, "vscknm"), r(Int, 32, "vsck")];
static WF32V_RF64VSCKNM: &[Slot] = &[w(Float, 32, "v"), r(Float, 64, "vscknm")];
static WF32V_RI32V: &[Slot] = &[w(Float, 32, "v"), r(Int, 32, "v")];
static WF32V_RI32VSCK: &[Slot] = &[w(Float, 32, "v"), r(Int, 32, "vsck")];
static WF32V_RI32V_RF32V: &[Slot] = &[w(Float, 32, "v"), r(Int, 32, "v"), r(Float, 32, "v")];
static WF32V_RP32VSCK_RP32VSCK_RF32VSCK: &[Slot] = &[w(Float, 32, "v"), r(Packed, 32, "vsck"), r(Packed, 32, "vsck"), r(Float, 32, "vsck")];
static WF32V_RP32V_RP32VSC_RF32VSC: &[Slot] = &[w(Float, 32, "v"), r(Packed, 32, "v"), r(Packed, 32, "vsc"), r(Float, 32, "vsc")];
static WF32V_RP8V: &[Slot] = &[w(Float, 32, "v"), r(Packed, 8, "v")];
static WF32V_RP8VSCK: &[Slot] = &[w(Float, 32, "v"), r(Packed, 8, "vsck")];
static WF32V_WI32S_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM: &[Slot] = &[w(Float, 32, "v"), w(Int, 32, "s"), r(Float, 32, "vscknm"), r(Float, 32, "vscknm"), r(Float, 32, "vscknm")];
static WF64V_RF32VSCKNM: &[Slot] = &[w(Float, 64, "v"), r(Float, 32, "vscknm")];
static WF64V_RF64VSCKNM: &[Slot] = &[w(Float, 64, "v"), r(Float, 64, "vscknm")];
static WF64V_RF64VSCKNM_RF64VSCKNM: &[Slot] = &[w(Float, 64, "v"), r(Float, 64, "vscknm"), r(Float, 64, "vscknm")];
static WF64V_RF64VSCKNM_RF64VSCKNM_RF64VSCKNM: &[Slot] = &[w(Float, 64, "v"), r(Float, 64, "vscknm"), r(Float, 64, "vscknm"), r(Float, 64, "vscknm")];
static WF64V_RF64VSCKNM_RI32VSCK: &[Slot] = &[w(Float, 64, "v"), r(Float, 64, "vscknm"), r(Int, 32, "vsck")];
static WF64V_RI32VSCK: &[Slot] = &[w(Float, 64, "v"), r(Int, 32, "vsck")];
static WF64V_RI32V_RF64V: &[Slot] = &[w(Float, 64, "v"), r(Int, 32, "v"), r(Float, 64, "v")];
static WF64V_WI32S_RF64VSCKNM_RF64VSCKNM_RF64VSCKNM: &[Slot] = &[w(Float, 64, "v"), w(Int, 32, "s"), r(Float, 64, "vscknm"), r(Float, 64, "vscknm"), r(Float, 64, "vscknm")];
static WI1024V_RI32VO_RI32SO: &[Slot] = &[w(Int, 1024, "v"), r(Int, 32, "vo"), r(Int, 32, "so")];
static WI1024V_RI64V2_RI64SO: &[Slot] = &[w(Int, 1024, "v"), r(Int, 64, "v").by(By::Base(2)), r(Int, 64, "so")];
static WI128S_RI128S_RI32SI: &[Slot] = &[w(Int, 128, "s"), r(Int, 128, "s"), r(Int, 32, "si")];
static WI128S_RI64S_RI32SI: &[Slot] = &[w(Int, 128, "s"), r(Int, 64, "s"), r(Int, 32, "si")];
static WI128V_RI128V_RI128V_RI128VC: &[Slot] = &[w(Int, 128, "v"), r(Int, 128, "v"), r(Int, 128, "v"), r(Int, 128, "vc")];
static WI128V_RI32V: &[Slot] = &[w(Int, 128, "v"), r(Int, 32, "v")];
static WI128V_RI32VO_RI32SO: &[Slot] = &[w(Int, 128, "v"), r(Int, 32, "vo"), r(Int, 32, "so")];
static WI128V_RI64V: &[Slot] = &[w(Int, 128, "v"), r(Int, 64, "v")];
static WI128V_RI64V2_RI64SO: &[Slot] = &[w(Int, 128, "v"), r(Int, 64, "v").by(By::Base(2)), r(Int, 64, "so")];
static WI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[w(Int, 128, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static WI128V_RI64VSCK_RI32VSCK_RI128V: &[Slot] = &[w(Int, 128, "v"), r(Int, 64, "vsck"), r(Int, 32, "vsck"), r(Int, 128, "v")];
static WI16IH_RI32K: &[Slot] = &[w(Int, 16, "ih"), r(Int, 32, "k")];
static WI16IH_RI32S: &[Slot] = &[w(Int, 16, "ih"), r(Int, 32, "s")];
static WI16V_RF16VNM: &[Slot] = &[w(Int, 16, "v"), r(Float, 16, "vnm")];
static WI16V_RF16VSCKNM: &[Slot] = &[w(Int, 16, "v"), r(Float, 16, "vscknm")];
static WI16V_RI16V: &[Slot] = &[w(Int, 16, "v"), r(Int, 16, "v")];
static WI16V_RI16VSCK: &[Slot] = &[w(Int, 16, "v"), r(Int, 16, "vsck")];
static WI16V_RI16VSCKNM: &[Slot] = &[w(Int, 16, "v"), r(Int, 16, "vscknm")];
static WI16V_RI16VSCKNM_RI16VSCKNM_RI32S: &[Slot] = &[w(Int, 16, "v"), r(Int, 16, "vscknm"), r(Int, 16, "vscknm"), r(Int, 32, "s")];
static WI16V_RI16VSCK_RI16VSCK: &[Slot] = &[w(Int, 16, "v"), r(Int, 16, "vsck"), r(Int, 16, "vsck")];
static WI16V_RI16VSCK_RI16VSCK_RI16VSCK: &[Slot] = &[w(Int, 16, "v"), r(Int, 16, "vsck"), r(Int, 16, "vsck"), r(Int, 16, "vsck")];
static WI16V_RI16V_RI16VSC: &[Slot] = &[w(Int, 16, "v"), r(Int, 16, "v"), r(Int, 16, "vsc")];
static WI16V_RI16V_RI16VSC_RI16VSC: &[Slot] = &[w(Int, 16, "v"), r(Int, 16, "v"), r(Int, 16, "vsc"), r(Int, 16, "vsc")];
static WI16V_RI16V_RI16VSC_RI32S: &[Slot] = &[w(Int, 16, "v"), r(Int, 16, "v"), r(Int, 16, "vsc"), r(Int, 32, "s")];
static WI256S_RI128S_RI32SI: &[Slot] = &[w(Int, 256, "s"), r(Int, 128, "s"), r(Int, 32, "si")];
static WI256S_RI64S_RI32SI: &[Slot] = &[w(Int, 256, "s"), r(Int, 64, "s"), r(Int, 32, "si")];
static WI256V_RI128V_RI128V_RI256VC: &[Slot] = &[w(Int, 256, "v"), r(Int, 128, "v"), r(Int, 128, "v"), r(Int, 256, "vc")];
static WI256V_RI32V_RI32V_RI256VC: &[Slot] = &[w(Int, 256, "v"), r(Int, 32, "v"), r(Int, 32, "v"), r(Int, 256, "vc")];
static WI256V_RI64V_RI64V_RI256VC: &[Slot] = &[w(Int, 256, "v"), r(Int, 64, "v"), r(Int, 64, "v"), r(Int, 256, "vc")];
static WI32S_RF16VNM_RF16VSCNM: &[Slot] = &[w(Int, 32, "s"), r(Float, 16, "vnm"), r(Float, 16, "vscnm")];
static WI32S_RF16VNM_RI16VSCNM: &[Slot] = &[w(Int, 32, "s"), r(Float, 16, "vnm"), r(Int, 16, "vscnm")];
static WI32S_RF16VSCKNM_RF16VSCKNM: &[Slot] = &[w(Int, 32, "s"), r(Float, 16, "vscknm"), r(Float, 16, "vscknm")];
static WI32S_RF16VSCKNM_RI16VSCKNM: &[Slot] = &[w(Int, 32, "s"), r(Float, 16, "vscknm"), r(Int, 16, "vscknm")];
static WI32S_RF32SCK: &[Slot] = &[w(Int, 32, "s"), r(Float, 32, "sck")];
static WI32S_RF32VNM_RF32VSCNM: &[Slot] = &[w(Int, 32, "s"), r(Float, 32, "vnm"), r(Float, 32, "vscnm")];
static WI32S_RF32VNM_RI32VSC: &[Slot] = &[w(Int, 32, "s"), r(Float, 32, "vnm"), r(Int, 32, "vsc")];
static WI32S_RF32VSCKNM_RF32VSCKNM: &[Slot] = &[w(Int, 32, "s"), r(Float, 32, "vscknm"), r(Float, 32, "vscknm")];
static WI32S_RF32VSCKNM_RI32VSCK: &[Slot] = &[w(Int, 32, "s"), r(Float, 32, "vscknm"), r(Int, 32, "vsck")];
static WI32S_RF64VSCKNM_RF64VSCKNM: &[Slot] = &[w(Int, 32, "s"), r(Float, 64, "vscknm"), r(Float, 64, "vscknm")];
static WI32S_RF64VSCKNM_RI32VSCK: &[Slot] = &[w(Int, 32, "s"), r(Float, 64, "vscknm"), r(Int, 32, "vsck")];
static WI32S_RI128S_RI32SI: &[Slot] = &[w(Int, 32, "s"), r(Int, 128, "s"), r(Int, 32, "si")];
static WI32S_RI16I: &[Slot] = &[w(Int, 32, "s"), r(Int, 16, "i")];
static WI32S_RI16IH: &[Slot] = &[w(Int, 32, "s"), r(Int, 16, "ih")];
static WI32S_RI16SCK: &[Slot] = &[w(Int, 32, "s"), r(Int, 16, "sck")];
static WI32S_RI16SCK_RI16SCK: &[Slot] = &[w(Int, 32, "s"), r(Int, 16, "sck"), r(Int, 16, "sck")];
static WI32S_RI16SCK_RI32SCK: &[Slot] = &[w(Int, 32, "s"), r(Int, 16, "sck"), r(Int, 32, "sck")];
static WI32S_RI16VSCK_RI16VSCK: &[Slot] = &[w(Int, 32, "s"), r(Int, 16, "vsck"), r(Int, 16, "vsck")];
static WI32S_RI16V_RI16V: &[Slot] = &[w(Int, 32, "s"), r(Int, 16, "v"), r(Int, 16, "v")];
static WI32S_RI16V_RI16VSC: &[Slot] = &[w(Int, 32, "s"), r(Int, 16, "v"), r(Int, 16, "vsc")];
static WI32S_RI32I: &[Slot] = &[w(Int, 32, "s"), r(Int, 32, "i")];
static WI32S_RI32S: &[Slot] = &[w(Int, 32, "s"), r(Int, 32, "s")];
static WI32S_RI32SCK: &[Slot] = &[w(Int, 32, "s"), r(Int, 32, "sck")];
static WI32S_RI32SCK_RI16SCK: &[Slot] = &[w(Int, 32, "s"), r(Int, 32, "sck"), r(Int, 16, "sck")];
static WI32S_RI32SCK_RI32SCK: &[Slot] = &[w(Int, 32, "s"), r(Int, 32, "sck"), r(Int, 32, "sck")];
static WI32S_RI32V: &[Slot] = &[w(Int, 32, "s"), r(Int, 32, "v")];
static WI32S_RI32VSCK_RI32VSCK: &[Slot] = &[w(Int, 32, "s"), r(Int, 32, "vsck"), r(Int, 32, "vsck")];
static WI32S_RI32V_RI32S0C: &[Slot] = &[w(Int, 32, "s"), r(Int, 32, "v"), r(Int, 32, "s0c")];
static WI32S_RI32V_RI32V: &[Slot] = &[w(Int, 32, "s"), r(Int, 32, "v"), r(Int, 32, "v")];
static WI32S_RI32V_RI32VSC: &[Slot] = &[w(Int, 32, "s"), r(Int, 32, "v"), r(Int, 32, "vsc")];
static WI32S_RI64SCK: &[Slot] = &[w(Int, 32, "s"), r(Int, 64, "sck")];
static WI32S_RI64S_RI32SI: &[Slot] = &[w(Int, 32, "s"), r(Int, 64, "s"), r(Int, 32, "si")];
static WI32S_RI64VSCK_RI64VSCK: &[Slot] = &[w(Int, 32, "s"), r(Int, 64, "vsck"), r(Int, 64, "vsck")];
static WI32S_RS64SCK: &[Slot] = &[w(Int, 32, "s"), r(SignExtended, 64, "sck")];
static WI32S_RS64VSCK_RS64VSCK: &[Slot] = &[w(Int, 32, "s"), r(SignExtended, 64, "vsck"), r(SignExtended, 64, "vsck")];
static WI32V: &[Slot] = &[w(Int, 32, "v")];
static WI32V_RF16VNM_RF16VSCNM: &[Slot] = &[w(Int, 32, "v"), r(Float, 16, "vnm"), r(Float, 16, "vscnm")];
static WI32V_RF16VSCKNM_RF16VSCKNM: &[Slot] = &[w(Int, 32, "v"), r(Float, 16, "vscknm"), r(Float, 16, "vscknm")];
static WI32V_RF32VNM: &[Slot] = &[w(Int, 32, "v"), r(Float, 32, "vnm")];
static WI32V_RF32VNM_RI32VSC_RI32VSC: &[Slot] = &[w(Int, 32, "v"), r(Float, 32, "vnm"), r(Int, 32, "vsc"), r(Int, 32, "vsc")];
static WI32V_RF32VSCKNM: &[Slot] = &[w(Int, 32, "v"), r(Float, 32, "vscknm")];
static WI32V_RF32VSCKNM_RI32VSCK_RI32VSCK: &[Slot] = &[w(Int, 32, "v"), r(Float, 32, "vscknm"), r(Int, 32, "vsck"), r(Int, 32, "vsck")];
static WI32V_RF64VSCKNM: &[Slot] = &[w(Int, 32, "v"), r(Float, 64, "vscknm")];
static WI32V_RI16V: &[Slot] = &[w(Int, 32, "v"), r(Int, 16, "v")];
static WI32V_RI16VSCK: &[Slot] = &[w(Int, 32, "v"), r(Int, 16, "vsck")];
static WI32V_RI16VSCK_RI16VSCK_RI32VSCK: &[Slot] = &[w(Int, 32, "v"), r(Int, 16, "vsck"), r(Int, 16, "vsck"), r(Int, 32, "vsck")];
static WI32V_RI16V_RI16VSC_RI32VSC: &[Slot] = &[w(Int, 32, "v"), r(Int, 16, "v"), r(Int, 16, "vsc"), r(Int, 32, "vsc")];
static WI32V_RI24VSCK_RI24VSCK_RI32VSCK: &[Slot] = &[w(Int, 32, "v"), r(Int, 24, "vsck"), r(Int, 24, "vsck"), r(Int, 32, "vsck")];
static WI32V_RI24V_RI24VSC_RI32VSC: &[Slot] = &[w(Int, 32, "v"), r(Int, 24, "v"), r(Int, 24, "vsc"), r(Int, 32, "vsc")];
static WI32V_RI32SCK_RI32S0C: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "sck"), r(Int, 32, "s0c")];
static WI32V_RI32V: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "v")];
static WI32V_RI32VNM_RI32VNM_RI32S: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vnm"), r(Int, 32, "vnm"), r(Int, 32, "s")];
static WI32V_RI32VNM_RI32VSCNM_RI32S: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vnm"), r(Int, 32, "vscnm"), r(Int, 32, "s")];
static WI32V_RI32VO_RI32SO: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vo"), r(Int, 32, "so")];
static WI32V_RI32VSCK: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vsck")];
static WI32V_RI32VSCKNM: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vscknm")];
static WI32V_RI32VSCKNM_RI32VNM_RI32S: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vscknm"), r(Int, 32, "vnm"), r(Int, 32, "s")];
static WI32V_RI32VSCKNM_RI32VSCKNM_RI32S: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vscknm"), r(Int, 32, "vscknm"), r(Int, 32, "s")];
static WI32V_RI32VSCK_RI32V: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vsck"), r(Int, 32, "v")];
static WI32V_RI32VSCK_RI32VSCK: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vsck"), r(Int, 32, "vsck")];
static WI32V_RI32VSCK_RI32VSCK_RI16VSCK: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vsck"), r(Int, 32, "vsck"), r(Int, 16, "vsck")];
static WI32V_RI32VSCK_RI32VSCK_RI32VSCK: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "vsck"), r(Int, 32, "vsck"), r(Int, 32, "vsck")];
static WI32V_RI32V_RI32SCK_RI32SCK: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "v"), r(Int, 32, "sck"), r(Int, 32, "sck")];
static WI32V_RI32V_RI32V: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "v"), r(Int, 32, "v")];
static WI32V_RI32V_RI32VSC: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "v"), r(Int, 32, "vsc")];
static WI32V_RI32V_RI32VSC_RI16VSC: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "v"), r(Int, 32, "vsc"), r(Int, 16, "vsc")];
static WI32V_RI32V_RI32VSC_RI32VSC: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "v"), r(Int, 32, "vsc"), r(Int, 32, "vsc")];
static WI32V_RI32V_RI32V_RI32V: &[Slot] = &[w(Int, 32, "v"), r(Int, 32, "v"), r(Int, 32, "v"), r(Int, 32, "v")];
static WI32V_RI64SO: &[Slot] = &[w(Int, 32, "v"), r(Int, 64, "so")];
static WI32V_RI64V: &[Slot] = &[w(Int, 32, "v"), r(Int, 64, "v")];
static WI32V_RI64V2_RI64SO: &[Slot] = &[w(Int, 32, "v"), r(Int, 64, "v").by(By::Base(2)), r(Int, 64, "so")];
static WI32V_RI64V3_RI32V_RI64SO: &[Slot] = &[w(Int, 32, "v"), r(Int, 64, "v").by(By::Base(3)), r(Int, 32, "v"), r(Int, 64, "so")];
static WI32V_RI64V3_RI64V_RI64SO: &[Slot] = &[w(Int, 32, "v"), r(Int, 64, "v").by(By::Base(3)), r(Int, 64, "v"), r(Int, 64, "so")];
static WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[w(Int, 32, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static WI32V_RI64V_RI32V: &[Slot] = &[w(Int, 32, "v"), r(Int, 64, "v"), r(Int, 32, "v")];
static WI32V_RI64V_RI64V: &[Slot] = &[w(Int, 32, "v"), r(Int, 64, "v"), r(Int, 64, "v")];
static WI32V_RP32VSCK_RP32VSCK_RI32VSCK: &[Slot] = &[w(Int, 32, "v"), r(Packed, 32, "vsck"), r(Packed, 32, "vsck"), r(Int, 32, "vsck")];
static WI32V_RP32V_RP32VSC_RI32VSC: &[Slot] = &[w(Int, 32, "v"), r(Packed, 32, "v"), r(Packed, 32, "vsc"), r(Int, 32, "vsc")];
static WI32V_RWI32V_RI32V_RI128V: &[Slot] = &[w(Int, 32, "v"), rw(Int, 32, "v"), r(Int, 32, "v"), r(Int, 128, "v")];
static WI32V_RWI32V_RI32V_RI256V: &[Slot] = &[w(Int, 32, "v"), rw(Int, 32, "v"), r(Int, 32, "v"), r(Int, 256, "v")];
static WI32V_WI32S_RI32VSCK_RI32VSCK: &[Slot] = &[w(Int, 32, "v"), w(Int, 32, "s"), r(Int, 32, "vsck"), r(Int, 32, "vsck")];
static WI32V_WI32S_RI32VSCK_RI32VSCK_RI32S: &[Slot] = &[w(Int, 32, "v"), w(Int, 32, "s"), r(Int, 32, "vsck"), r(Int, 32, "vsck"), r(Int, 32, "s")];
static WI32V_WI32S_RI32V_RI32V: &[Slot] = &[w(Int, 32, "v"), w(Int, 32, "s"), r(Int, 32, "v"), r(Int, 32, "v")];
static WI32V_WI32S_RI32V_RI32VSC: &[Slot] = &[w(Int, 32, "v"), w(Int, 32, "s"), r(Int, 32, "v"), r(Int, 32, "vsc")];
static WI32V_WI32S_RI32V_RI32VSC_RI32S: &[Slot] = &[w(Int, 32, "v"), w(Int, 32, "s"), r(Int, 32, "v"), r(Int, 32, "vsc"), r(Int, 32, "s")];
static WI32V_WI32S_RI32V_RI32V_RI32S: &[Slot] = &[w(Int, 32, "v"), w(Int, 32, "s"), r(Int, 32, "v"), r(Int, 32, "v"), r(Int, 32, "s")];
static WI512S_RI128S_RI32SI: &[Slot] = &[w(Int, 512, "s"), r(Int, 128, "s"), r(Int, 32, "si")];
static WI512S_RI64S_RI32SI: &[Slot] = &[w(Int, 512, "s"), r(Int, 64, "s"), r(Int, 32, "si")];
static WI64S: &[Slot] = &[w(Int, 64, "s")];
static WI64S_RI128S_RI32SI: &[Slot] = &[w(Int, 64, "s"), r(Int, 128, "s"), r(Int, 32, "si")];
static WI64S_RI16L: &[Slot] = &[w(Int, 64, "s"), r(Int, 16, "l")];
static WI64S_RI32I: &[Slot] = &[w(Int, 64, "s"), r(Int, 32, "i")];
static WI64S_RI32SCK: &[Slot] = &[w(Int, 64, "s"), r(Int, 32, "sck")];
static WI64S_RI32SCK_RI32SCK: &[Slot] = &[w(Int, 64, "s"), r(Int, 32, "sck"), r(Int, 32, "sck")];
static WI64S_RI64S: &[Slot] = &[w(Int, 64, "s"), r(Int, 64, "s")];
static WI64S_RI64SCK: &[Slot] = &[w(Int, 64, "s"), r(Int, 64, "sck")];
static WI64S_RI64SCK_RI32SCK: &[Slot] = &[w(Int, 64, "s"), r(Int, 64, "sck"), r(Int, 32, "sck")];
static WI64S_RI64SCK_RI64SCK: &[Slot] = &[w(Int, 64, "s"), r(Int, 64, "sck"), r(Int, 64, "sck")];
static WI64S_RI64S_RI32SI: &[Slot] = &[w(Int, 64, "s"), r(Int, 64, "s"), r(Int, 32, "si")];
static WI64V_RI32V: &[Slot] = &[w(Int, 64, "v"), r(Int, 32, "v")];
static WI64V_RI32VO_RI32SO: &[Slot] = &[w(Int, 64, "v"), r(Int, 32, "vo"), r(Int, 32, "so")];
static WI64V_RI32VSCK_RI64VSCK: &[Slot] = &[w(Int, 64, "v"), r(Int, 32, "vsck"), r(Int, 64, "vsck")];
static WI64V_RI32V_RI64V: &[Slot] = &[w(Int, 64, "v"), r(Int, 32, "v"), r(Int, 64, "v")];
static WI64V_RI32V_RI64V_RI64V: &[Slot] = &[w(Int, 64, "v"), r(Int, 32, "v"), r(Int, 64, "v"), r(Int, 64, "v")];
static WI64V_RI64V: &[Slot] = &[w(Int, 64, "v"), r(Int, 64, "v")];
static WI64V_RI64V2_RI64SO: &[Slot] = &[w(Int, 64, "v"), r(Int, 64, "v").by(By::Base(2)), r(Int, 64, "so")];
static WI64V_RI64V3_RI128V_RI64SO: &[Slot] = &[w(Int, 64, "v"), r(Int, 64, "v").by(By::Base(3)), r(Int, 128, "v"), r(Int, 64, "so")];
static WI64V_RI64V3_RI64V_RI64SO: &[Slot] = &[w(Int, 64, "v"), r(Int, 64, "v").by(By::Base(3)), r(Int, 64, "v"), r(Int, 64, "so")];
static WI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[w(Int, 64, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static WI64V_RI64VSCK_RI32VSCK_RI64VSCK: &[Slot] = &[w(Int, 64, "v"), r(Int, 64, "vsck"), r(Int, 32, "vsck"), r(Int, 64, "vsck")];
static WI64V_RI64V_RI128V: &[Slot] = &[w(Int, 64, "v"), r(Int, 64, "v"), r(Int, 128, "v")];
static WI64V_RI64V_RI64V: &[Slot] = &[w(Int, 64, "v"), r(Int, 64, "v"), r(Int, 64, "v")];
static WI64V_RWI32V_RI32V_RI256V: &[Slot] = &[w(Int, 64, "v"), rw(Int, 32, "v"), r(Int, 32, "v"), r(Int, 256, "v")];
static WI64V_WI32S_RI32VSCK_RI32VSCK_RI64VSCK: &[Slot] = &[w(Int, 64, "v"), w(Int, 32, "s"), r(Int, 32, "vsck"), r(Int, 32, "vsck"), r(Int, 64, "vsck")];
static WI96S_RI128S_RI32SI: &[Slot] = &[w(Int, 96, "s"), r(Int, 128, "s"), r(Int, 32, "si")];
static WI96S_RI64S_RI32SI: &[Slot] = &[w(Int, 96, "s"), r(Int, 64, "s"), r(Int, 32, "si")];
static WI96V_RI32V: &[Slot] = &[w(Int, 96, "v"), r(Int, 32, "v")];
static WI96V_RI32VO_RI32SO: &[Slot] = &[w(Int, 96, "v"), r(Int, 32, "vo"), r(Int, 32, "so")];
static WI96V_RI64V: &[Slot] = &[w(Int, 96, "v"), r(Int, 64, "v")];
static WI96V_RI64V2_RI64SO: &[Slot] = &[w(Int, 96, "v"), r(Int, 64, "v").by(By::Base(2)), r(Int, 64, "so")];
static WI96V_RI64VOIDXENOFFEN_RI128S_RI32SZ: &[Slot] = &[w(Int, 96, "v"), r(Int, 64, "vo").by(By::Fields(&[F::Idxen, F::Offen], &[0, 32, 32, 64])), r(Int, 128, "s"), r(Int, 32, "sz")];
static WP128V_RI32V: &[Slot] = &[w(Packed, 128, "v"), r(Int, 32, "v")];
static WP128V_RI32V_RI64V_RI64V: &[Slot] = &[w(Packed, 128, "v"), r(Int, 32, "v"), r(Int, 64, "v"), r(Int, 64, "v")];
static WP16V_RF32VSCK_RF32VSCK: &[Slot] = &[w(Packed, 16, "v"), r(Float, 32, "vsck"), r(Float, 32, "vsck")];
static WP16V_RF32V_RF32VSC: &[Slot] = &[w(Packed, 16, "v"), r(Float, 32, "v"), r(Float, 32, "vsc")];
static WP16V_RP32V: &[Slot] = &[w(Packed, 16, "v"), r(Packed, 32, "v")];
static WP16V_RP32VNM_RP32VSCNM_RP32VSCNM: &[Slot] = &[w(Packed, 16, "v"), r(Packed, 32, "vnm"), r(Packed, 32, "vscnm"), r(Packed, 32, "vscnm")];
static WP16V_RP32VN_RP32VSCN_RP16VSCN: &[Slot] = &[w(Packed, 16, "v"), r(Packed, 32, "vn"), r(Packed, 32, "vscn"), r(Packed, 16, "vscn")];
static WP16V_RP32VSCK: &[Slot] = &[w(Packed, 16, "v"), r(Packed, 32, "vsck")];
static WP16V_RP32VSCKN_RP32VSCKN_RP16VSCKN: &[Slot] = &[w(Packed, 16, "v"), r(Packed, 32, "vsckn"), r(Packed, 32, "vsckn"), r(Packed, 16, "vsckn")];
static WP16V_RP32VSCNM_RP32VSCNM_RP32VSCNM: &[Slot] = &[w(Packed, 16, "v"), r(Packed, 32, "vscnm"), r(Packed, 32, "vscnm"), r(Packed, 32, "vscnm")];
static WP32S_RF16SKNM: &[Slot] = &[w(Packed, 32, "s"), r(Float, 16, "sknm")];
static WP32V_RF16VNM_RF16VSCNM: &[Slot] = &[w(Packed, 32, "v"), r(Float, 16, "vnm"), r(Float, 16, "vscnm")];
static WP32V_RF16VSCKNM_RF16VSCKNM: &[Slot] = &[w(Packed, 32, "v"), r(Float, 16, "vscknm"), r(Float, 16, "vscknm")];
static WP32V_RF32VNM_RF32VNM: &[Slot] = &[w(Packed, 32, "v"), r(Float, 32, "vnm"), r(Float, 32, "vnm")];
static WP32V_RF32VNM_RF32VSCNM: &[Slot] = &[w(Packed, 32, "v"), r(Float, 32, "vnm"), r(Float, 32, "vscnm")];
static WP32V_RF32VSCKNM_RF32VSCKNM: &[Slot] = &[w(Packed, 32, "v"), r(Float, 32, "vscknm"), r(Float, 32, "vscknm")];
static WP32V_RI32V: &[Slot] = &[w(Packed, 32, "v"), r(Int, 32, "v")];
static WP32V_RI32VSCK_RI32VSCK: &[Slot] = &[w(Packed, 32, "v"), r(Int, 32, "vsck"), r(Int, 32, "vsck")];
static WP32V_RI32V_RI32VSC: &[Slot] = &[w(Packed, 32, "v"), r(Int, 32, "v"), r(Int, 32, "vsc")];
static WP32V_RI32V_RP32V: &[Slot] = &[w(Packed, 32, "v"), r(Int, 32, "v"), r(Packed, 32, "v")];
static WP32V_RP32VNM_RP32VSCNM_RP32VSCNM: &[Slot] = &[w(Packed, 32, "v"), r(Packed, 32, "vnm"), r(Packed, 32, "vscnm"), r(Packed, 32, "vscnm")];
static WP32V_RP32VSCK_RP32VSCK: &[Slot] = &[w(Packed, 32, "v"), r(Packed, 32, "vsck"), r(Packed, 32, "vsck")];
static WP32V_RP32VSCK_RP32VSCK_RP32VSCK: &[Slot] = &[w(Packed, 32, "v"), r(Packed, 32, "vsck"), r(Packed, 32, "vsck"), r(Packed, 32, "vsck")];
static WP32V_RP32VSCNM_RP32VSCNM_RP32VSCNM: &[Slot] = &[w(Packed, 32, "v"), r(Packed, 32, "vscnm"), r(Packed, 32, "vscnm"), r(Packed, 32, "vscnm")];
static WP64V_RI32V: &[Slot] = &[w(Packed, 64, "v"), r(Int, 32, "v")];
static WP64V_RI32V_RI32V_RI32V: &[Slot] = &[w(Packed, 64, "v"), r(Int, 32, "v"), r(Int, 32, "v"), r(Int, 32, "v")];
static WP64V_RP16VSCK: &[Slot] = &[w(Packed, 64, "v"), r(Packed, 16, "vsck")];
static WP8V_RF32VSCK_RI32VSCK: &[Slot] = &[w(Packed, 8, "v"), r(Float, 32, "vsck"), r(Int, 32, "vsck")];
static WP8V_RF32V_RI32VSC: &[Slot] = &[w(Packed, 8, "v"), r(Float, 32, "v"), r(Int, 32, "vsc")];
static WS64S_RS64SCK_RI32SCK: &[Slot] = &[w(SignExtended, 64, "s"), r(SignExtended, 64, "sck"), r(Int, 32, "sck")];
static WS64V_RI32VSCK_RS64VSCK: &[Slot] = &[w(SignExtended, 64, "v"), r(Int, 32, "vsck"), r(SignExtended, 64, "vsck")];
static WS64V_RI32V_RS64V: &[Slot] = &[w(SignExtended, 64, "v"), r(Int, 32, "v"), r(SignExtended, 64, "v")];
static WS64V_WI32S_RI32VSCK_RI32VSCK_RS64VSCK: &[Slot] = &[w(SignExtended, 64, "v"), w(Int, 32, "s"), r(Int, 32, "vsck"), r(Int, 32, "vsck"), r(SignExtended, 64, "vsck")];

pub static OPS: &[Op] = &[
    op("buffer_atomic_add_f32", "buffer.atomic.add.f32", Vmem, &[Atomic, FloatAtomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 86)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_add_f32", "buffer.atomic.add.f32", Vmem, &[Atomic, FloatAtomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 86)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_add_u32", "buffer.atomic.add.u32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 53)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_add_u32", "buffer.atomic.add.u32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 53)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_add_u64", "buffer.atomic.add.u64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 67)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_add_u64", "buffer.atomic.add.u64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 67)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_and_b32", "buffer.atomic.and.b32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 60)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_and_b32", "buffer.atomic.and.b32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 60)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_and_b64", "buffer.atomic.and.b64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 73)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_and_b64", "buffer.atomic.and.b64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 73)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_cmpswap_b32", "buffer.atomic.cmpswap.b32", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 52)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_cmpswap_b32", "buffer.atomic.cmpswap.b32", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 52)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_cmpswap_b64", "buffer.atomic.cmpswap.b64", Vmem, &[Atomic], RI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 66)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_cmpswap_b64", "buffer.atomic.cmpswap.b64", Vmem, &[Atomic], RWI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 66)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_cond_sub_u32", "buffer.atomic.cond.sub.u32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 80)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_cond_sub_u32", "buffer.atomic.cond.sub.u32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 80)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_dec_u32", "buffer.atomic.dec.u32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 64)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_dec_u32", "buffer.atomic.dec.u32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 64)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_dec_u64", "buffer.atomic.dec.u64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 77)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_dec_u64", "buffer.atomic.dec.u64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 77)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_inc_u32", "buffer.atomic.inc.u32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 63)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_inc_u32", "buffer.atomic.inc.u32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 63)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_inc_u64", "buffer.atomic.inc.u64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 76)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_inc_u64", "buffer.atomic.inc.u64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 76)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_max_i32", "buffer.atomic.max.i32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 58)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_max_i32", "buffer.atomic.max.i32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 58)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_max_i64", "buffer.atomic.max.i64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 71)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_max_i64", "buffer.atomic.max.i64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 71)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_max_num_f32", "buffer.atomic.max.f32", Vmem, &[Atomic, FloatAtomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 82)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_max_num_f32", "buffer.atomic.max.f32", Vmem, &[Atomic, FloatAtomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 82)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_max_u32", "buffer.atomic.max.u32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 59)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_max_u32", "buffer.atomic.max.u32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 59)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_max_u64", "buffer.atomic.max.u64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 72)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_max_u64", "buffer.atomic.max.u64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 72)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_min_i32", "buffer.atomic.min.i32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 56)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_min_i32", "buffer.atomic.min.i32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 56)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_min_i64", "buffer.atomic.min.i64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 69)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_min_i64", "buffer.atomic.min.i64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 69)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_min_num_f32", "buffer.atomic.min.f32", Vmem, &[Atomic, FloatAtomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 81)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_min_num_f32", "buffer.atomic.min.f32", Vmem, &[Atomic, FloatAtomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 81)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_min_u32", "buffer.atomic.min.u32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 57)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_min_u32", "buffer.atomic.min.u32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 57)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_min_u64", "buffer.atomic.min.u64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 70)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_min_u64", "buffer.atomic.min.u64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 70)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_or_b32", "buffer.atomic.or.b32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 61)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_or_b32", "buffer.atomic.or.b32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 61)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_or_b64", "buffer.atomic.or.b64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 74)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_or_b64", "buffer.atomic.or.b64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 74)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_pk_add_bf16", "buffer.atomic.pk.add.bf16", Vmem, &[Atomic, FloatAtomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 90)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_pk_add_bf16", "buffer.atomic.pk.add.bf16", Vmem, &[Atomic, FloatAtomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 90)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_pk_add_f16", "buffer.atomic.pk.add.f16", Vmem, &[Atomic, FloatAtomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 89)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_pk_add_f16", "buffer.atomic.pk.add.f16", Vmem, &[Atomic, FloatAtomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 89)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_sub_clamp_u32", "buffer.atomic.sub.clamp.u32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 55)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_sub_clamp_u32", "buffer.atomic.sub.clamp.u32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 55)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_sub_u32", "buffer.atomic.sub.u32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 54)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_sub_u32", "buffer.atomic.sub.u32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 54)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_sub_u64", "buffer.atomic.sub.u64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 68)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_sub_u64", "buffer.atomic.sub.u64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 68)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_swap_b32", "buffer.atomic.swap.b32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 51)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_swap_b32", "buffer.atomic.swap.b32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 51)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_swap_b64", "buffer.atomic.swap.b64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 65)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_swap_b64", "buffer.atomic.swap.b64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 65)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_atomic_xor_b32", "buffer.atomic.xor.b32", Vmem, &[Atomic], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 62)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_atomic_xor_b32", "buffer.atomic.xor.b32", Vmem, &[Atomic], RWI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 62)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_atomic_xor_b64", "buffer.atomic.xor.b64", Vmem, &[Atomic], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4, 75)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_atomic_xor_b64", "buffer.atomic.xor.b64", Vmem, &[Atomic], RWI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4A, 75)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_load_b128", "buffer.load.b128", Vmem, &[Load], WI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 23)]).moves(16, LOAD).reads(&[EXEC]),
    op("buffer_load_b32", "buffer.load.b32", Vmem, &[Load], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 20)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_load_b64", "buffer.load.b64", Vmem, &[Load], WI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 21)]).moves(8, LOAD).reads(&[EXEC]),
    op("buffer_load_b96", "buffer.load.b96", Vmem, &[Load], WI96V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 22)]).moves(12, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_b16", "buffer.load.d16.b16", Vmem, &[Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 32)]).moves(2, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_format_x", "buffer.load.d16.format.x", Vmem, &[Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 8)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_format_xy", "buffer.load.d16.format.xy", Vmem, &[Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 9)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_format_xyz", "buffer.load.d16.format.xyz", Vmem, &[Load, Partial], WI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 10)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_format_xyzw", "buffer.load.d16.format.xyzw", Vmem, &[Load, Partial], WI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 11)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_hi_b16", "buffer.load.d16.hi.b16", Vmem, &[Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 35)]).moves(2, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_hi_format_x", "buffer.load.d16.hi.format.x", Vmem, &[Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 38)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_hi_i8", "buffer.load.d16.hi.i8", Vmem, &[Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 34)]).moves(1, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_hi_u8", "buffer.load.d16.hi.u8", Vmem, &[Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 33)]).moves(1, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_i8", "buffer.load.d16.i8", Vmem, &[Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 31)]).moves(1, LOAD).reads(&[EXEC]),
    op("buffer_load_d16_u8", "buffer.load.d16.u8", Vmem, &[Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 30)]).moves(1, LOAD).reads(&[EXEC]),
    op("buffer_load_format_x", "buffer.load.format.x", Vmem, &[Load], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 0)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_load_format_xy", "buffer.load.format.xy", Vmem, &[Load], WI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 1)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_load_format_xyz", "buffer.load.format.xyz", Vmem, &[Load], WI96V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 2)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_load_format_xyzw", "buffer.load.format.xyzw", Vmem, &[Load], WI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 3)]).moves(4, LOAD).reads(&[EXEC]),
    op("buffer_load_i16", "buffer.load.i16", Vmem, &[Load], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 19)]).moves(2, LOAD).reads(&[EXEC]),
    op("buffer_load_i8", "buffer.load.i8", Vmem, &[Load], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 17)]).moves(1, LOAD).reads(&[EXEC]),
    op("buffer_load_u16", "buffer.load.u16", Vmem, &[Load], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 18)]).moves(2, LOAD).reads(&[EXEC]),
    op("buffer_load_u8", "buffer.load.u8", Vmem, &[Load], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 16)]).moves(1, LOAD).reads(&[EXEC]),
    op("buffer_store_b128", "buffer.store.b128", Vmem, &[Store], RI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 29)]).moves(16, STORE).reads(&[EXEC]),
    op("buffer_store_b16", "buffer.store.b16", Vmem, &[Store], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 25)]).moves(2, STORE).reads(&[EXEC]),
    op("buffer_store_b32", "buffer.store.b32", Vmem, &[Store], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 26)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_store_b64", "buffer.store.b64", Vmem, &[Store], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 27)]).moves(8, STORE).reads(&[EXEC]),
    op("buffer_store_b8", "buffer.store.b8", Vmem, &[Store], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 24)]).moves(1, STORE).reads(&[EXEC]),
    op("buffer_store_b96", "buffer.store.b96", Vmem, &[Store], RI96V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 28)]).moves(12, STORE).reads(&[EXEC]),
    op("buffer_store_d16_format_x", "buffer.store.d16.format.x", Vmem, &[Store, Partial], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 12)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_store_d16_format_xy", "buffer.store.d16.format.xy", Vmem, &[Store, Partial], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 13)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_store_d16_format_xyz", "buffer.store.d16.format.xyz", Vmem, &[Store, Partial], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 14)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_store_d16_format_xyzw", "buffer.store.d16.format.xyzw", Vmem, &[Store, Partial], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 15)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_store_d16_hi_b16", "buffer.store.d16.hi.b16", Vmem, &[Store, Partial], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 37)]).moves(2, STORE).reads(&[EXEC]),
    op("buffer_store_d16_hi_b8", "buffer.store.d16.hi.b8", Vmem, &[Store, Partial], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 36)]).moves(1, STORE).reads(&[EXEC]),
    op("buffer_store_d16_hi_format_x", "buffer.store.d16.hi.format.x", Vmem, &[Store, Partial], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 39)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_store_format_x", "buffer.store.format.x", Vmem, &[Store], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 4)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_store_format_xy", "buffer.store.format.xy", Vmem, &[Store], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 5)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_store_format_xyz", "buffer.store.format.xyz", Vmem, &[Store], RI96V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 6)]).moves(4, STORE).reads(&[EXEC]),
    op("buffer_store_format_xyzw", "buffer.store.format.xyzw", Vmem, &[Store], RI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 7)]).moves(4, STORE).reads(&[EXEC]),
    op("ds_add_f32", "ds.add.f32", Ds, &[Atomic, Lds], RI32V_RF32V, &[(&DS_2, 21)]).moves(4, DS).reads(&[EXEC]),
    op("ds_add_rtn_f32", "ds.add.rtn.f32", Ds, &[Atomic, Lds], WF32V_RI32V_RF32V, &[(&DS_3, 121)]).moves(4, DS).reads(&[EXEC]),
    op("ds_add_rtn_u32", "ds.add.rtn.u32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 32)]).moves(4, DS).reads(&[EXEC]),
    op("ds_add_rtn_u64", "ds.add.rtn.u64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 96)]).moves(8, DS).reads(&[EXEC]),
    op("ds_add_u32", "ds.add.u32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 0)]).moves(4, DS).reads(&[EXEC]),
    op("ds_add_u64", "ds.add.u64", Ds, &[Atomic, Lds], RI32V_RI64V, &[(&DS_2, 64)]).moves(8, DS).reads(&[EXEC]),
    op("ds_and_b32", "ds.and.b32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 9)]).moves(4, DS).reads(&[EXEC]),
    op("ds_and_b64", "ds.and.b64", Ds, &[Atomic, Lds], RI32V_RI64V, &[(&DS_2, 73)]).moves(8, DS).reads(&[EXEC]),
    op("ds_and_rtn_b32", "ds.and.rtn.b32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 41)]).moves(4, DS).reads(&[EXEC]),
    op("ds_and_rtn_b64", "ds.and.rtn.b64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 105)]).moves(8, DS).reads(&[EXEC]),
    op("ds_append", "ds.append", Ds, &[Foreign, Atomic, Lds], WI32V, &[(&DS_1, 62)]).moves(4, DS).reads(&[EXEC]),
    op("ds_bpermute_b32", "ds.bpermute.b32", Ds, &[CrossLane], WI32V_RI32V_RI32V, &[(&DS_3, 179)]).moves(4, DS).reads(&[EXEC]),
    op("ds_bpermute_fi_b32", "ds.bpermute.fi.b32", Ds, &[CrossLane], WI32V_RI32V_RI32V, &[(&DS_3, 205)]).moves(4, DS).reads(&[EXEC]),
    op("ds_bvh_stack_push4_pop1_rtn_b32", "ds.bvh.stack.push4.pop1.rtn.b32", Ds, &[Foreign, Atomic, Lds], WI32V_RWI32V_RI32V_RI128V, &[(&DS_4, 224)]).moves(4, DS).reads(&[EXEC]),
    op("ds_bvh_stack_push8_pop1_rtn_b32", "ds.bvh.stack.push8.pop1.rtn.b32", Ds, &[Foreign, Atomic, Lds], WI32V_RWI32V_RI32V_RI256V, &[(&DS_4, 225)]).moves(4, DS).reads(&[EXEC]),
    op("ds_bvh_stack_push8_pop2_rtn_b64", "ds.bvh.stack.push8.pop2.rtn.b64", Ds, &[Foreign, Atomic, Lds], WI64V_RWI32V_RI32V_RI256V, &[(&DS_4, 226)]).moves(8, DS).reads(&[EXEC]),
    op("ds_cmpstore_b32", "ds.cmpstore.b32", Ds, &[Atomic, Lds], RI32V_RI32V_RI32V, &[(&DS_3A, 16)]).moves(4, DS).reads(&[EXEC]),
    op("ds_cmpstore_b64", "ds.cmpstore.b64", Ds, &[Atomic, Lds], RI32V_RI64V_RI64V, &[(&DS_3A, 80)]).moves(8, DS).reads(&[EXEC]),
    op("ds_cmpstore_rtn_b32", "ds.cmpstore.rtn.b32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V_RI32V, &[(&DS_4, 48)]).moves(4, DS).reads(&[EXEC]),
    op("ds_cmpstore_rtn_b64", "ds.cmpstore.rtn.b64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V_RI64V, &[(&DS_4, 112)]).moves(8, DS).reads(&[EXEC]),
    op("ds_cond_sub_rtn_u32", "ds.cond.sub.rtn.u32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 168)]).moves(4, DS).reads(&[EXEC]),
    op("ds_cond_sub_u32", "ds.cond.sub.u32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 152)]).moves(4, DS).reads(&[EXEC]),
    op("ds_condxchg32_rtn_b64", "ds.condxchg32.rtn.b64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 126)]).moves(8, DS).reads(&[EXEC]),
    op("ds_consume", "ds.consume", Ds, &[Foreign, Atomic, Lds], WI32V, &[(&DS_1, 61)]).moves(4, DS).reads(&[EXEC]),
    op("ds_dec_rtn_u32", "ds.dec.rtn.u32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 36)]).moves(4, DS).reads(&[EXEC]),
    op("ds_dec_rtn_u64", "ds.dec.rtn.u64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 100)]).moves(8, DS).reads(&[EXEC]),
    op("ds_dec_u32", "ds.dec.u32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 4)]).moves(4, DS).reads(&[EXEC]),
    op("ds_dec_u64", "ds.dec.u64", Ds, &[Atomic, Lds], RI32V_RI64V, &[(&DS_2, 68)]).moves(8, DS).reads(&[EXEC]),
    op("ds_inc_rtn_u32", "ds.inc.rtn.u32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 35)]).moves(4, DS).reads(&[EXEC]),
    op("ds_inc_rtn_u64", "ds.inc.rtn.u64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 99)]).moves(8, DS).reads(&[EXEC]),
    op("ds_inc_u32", "ds.inc.u32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 3)]).moves(4, DS).reads(&[EXEC]),
    op("ds_inc_u64", "ds.inc.u64", Ds, &[Atomic, Lds], RI32V_RI64V, &[(&DS_2, 67)]).moves(8, DS).reads(&[EXEC]),
    op("ds_load_2addr_b32", "ds.load.2addr.b32", Ds, &[Load, Lds], WP64V_RI32V, &[(&DS_2A, 55)]).moves(4, DS).reads(&[EXEC]),
    op("ds_load_2addr_b64", "ds.load.2addr.b64", Ds, &[Load, Lds], WP128V_RI32V, &[(&DS_2A, 119)]).moves(8, DS).reads(&[EXEC]),
    op("ds_load_2addr_stride64_b32", "ds.load.2addr.stride64.b32", Ds, &[Load, Lds, Stride64], WP64V_RI32V, &[(&DS_2A, 56)]).moves(4, DS).reads(&[EXEC]),
    op("ds_load_2addr_stride64_b64", "ds.load.2addr.stride64.b64", Ds, &[Load, Lds, Stride64], WP128V_RI32V, &[(&DS_2A, 120)]).moves(8, DS).reads(&[EXEC]),
    op("ds_load_addtid_b32", "ds.load.addtid.b32", Ds, &[Foreign, Load, Lds], WI32V, &[(&DS_1, 177)]).moves(4, DS).reads(&[EXEC, M0]),
    op("ds_load_b128", "ds.load.b128", Ds, &[Load, Lds], WI128V_RI32V, &[(&DS_2B, 255)]).moves(16, DS).reads(&[EXEC]),
    op("ds_load_b32", "ds.load.b32", Ds, &[Load, Lds], WI32V_RI32V, &[(&DS_2B, 54)]).moves(4, DS).reads(&[EXEC]),
    op("ds_load_b64", "ds.load.b64", Ds, &[Load, Lds], WI64V_RI32V, &[(&DS_2B, 118)]).moves(8, DS).reads(&[EXEC]),
    op("ds_load_b96", "ds.load.b96", Ds, &[Load, Lds], WI96V_RI32V, &[(&DS_2B, 254)]).moves(12, DS).reads(&[EXEC]),
    op("ds_load_i16", "ds.load.i16", Ds, &[Load, Lds], WI32V_RI32V, &[(&DS_2B, 59)]).moves(2, DS).reads(&[EXEC]),
    op("ds_load_i8", "ds.load.i8", Ds, &[Load, Lds], WI32V_RI32V, &[(&DS_2B, 57)]).moves(1, DS).reads(&[EXEC]),
    op("ds_load_i8_d16", "ds.load.d16.i8", Ds, &[Load, Lds, Partial], WP32V_RI32V, &[(&DS_2B, 164)]).moves(1, DS).reads(&[EXEC]),
    op("ds_load_i8_d16_hi", "ds.load.d16.hi.i8", Ds, &[Load, Lds, Partial], WP32V_RI32V, &[(&DS_2B, 165)]).moves(1, DS).reads(&[EXEC]),
    op("ds_load_u16", "ds.load.u16", Ds, &[Load, Lds], WI32V_RI32V, &[(&DS_2B, 60)]).moves(2, DS).reads(&[EXEC]),
    op("ds_load_u16_d16", "ds.load.d16.u16", Ds, &[Load, Lds, Partial], WP32V_RI32V, &[(&DS_2B, 166)]).moves(2, DS).reads(&[EXEC]),
    op("ds_load_u16_d16_hi", "ds.load.d16.hi.u16", Ds, &[Load, Lds, Partial], WP32V_RI32V, &[(&DS_2B, 167)]).moves(2, DS).reads(&[EXEC]),
    op("ds_load_u8", "ds.load.u8", Ds, &[Load, Lds], WI32V_RI32V, &[(&DS_2B, 58)]).moves(1, DS).reads(&[EXEC]),
    op("ds_load_u8_d16", "ds.load.d16.u8", Ds, &[Load, Lds, Partial], WP32V_RI32V, &[(&DS_2B, 162)]).moves(1, DS).reads(&[EXEC]),
    op("ds_load_u8_d16_hi", "ds.load.d16.hi.u8", Ds, &[Load, Lds, Partial], WP32V_RI32V, &[(&DS_2B, 163)]).moves(1, DS).reads(&[EXEC]),
    op("ds_max_i32", "ds.max.i32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 6)]).moves(4, DS).reads(&[EXEC]),
    op("ds_max_i64", "ds.max.i64", Ds, &[Atomic, Lds], RI32V_RS64V, &[(&DS_2, 70)]).moves(8, DS).reads(&[EXEC]),
    op("ds_max_num_f32", "ds.max.f32", Ds, &[Atomic, Lds], RI32V_RF32V, &[(&DS_2, 19)]).moves(4, DS).reads(&[EXEC]),
    op("ds_max_num_f64", "ds.max.f64", Ds, &[Atomic, Lds], RI32V_RF64V, &[(&DS_2, 83)]).moves(8, DS).reads(&[EXEC]),
    op("ds_max_num_rtn_f32", "ds.max.rtn.f32", Ds, &[Atomic, Lds], WF32V_RI32V_RF32V, &[(&DS_3, 51)]).moves(4, DS).reads(&[EXEC]),
    op("ds_max_num_rtn_f64", "ds.max.rtn.f64", Ds, &[Atomic, Lds], WF64V_RI32V_RF64V, &[(&DS_3, 115)]).moves(8, DS).reads(&[EXEC]),
    op("ds_max_rtn_i32", "ds.max.rtn.i32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 38)]).moves(4, DS).reads(&[EXEC]),
    op("ds_max_rtn_i64", "ds.max.rtn.i64", Ds, &[Atomic, Lds], WS64V_RI32V_RS64V, &[(&DS_3, 102)]).moves(8, DS).reads(&[EXEC]),
    op("ds_max_rtn_u32", "ds.max.rtn.u32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 40)]).moves(4, DS).reads(&[EXEC]),
    op("ds_max_rtn_u64", "ds.max.rtn.u64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 104)]).moves(8, DS).reads(&[EXEC]),
    op("ds_max_u32", "ds.max.u32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 8)]).moves(4, DS).reads(&[EXEC]),
    op("ds_max_u64", "ds.max.u64", Ds, &[Atomic, Lds], RI32V_RI64V, &[(&DS_2, 72)]).moves(8, DS).reads(&[EXEC]),
    op("ds_min_i32", "ds.min.i32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 5)]).moves(4, DS).reads(&[EXEC]),
    op("ds_min_i64", "ds.min.i64", Ds, &[Atomic, Lds], RI32V_RS64V, &[(&DS_2, 69)]).moves(8, DS).reads(&[EXEC]),
    op("ds_min_num_f32", "ds.min.f32", Ds, &[Atomic, Lds], RI32V_RF32V, &[(&DS_2, 18)]).moves(4, DS).reads(&[EXEC]),
    op("ds_min_num_f64", "ds.min.f64", Ds, &[Atomic, Lds], RI32V_RF64V, &[(&DS_2, 82)]).moves(8, DS).reads(&[EXEC]),
    op("ds_min_num_rtn_f32", "ds.min.rtn.f32", Ds, &[Atomic, Lds], WF32V_RI32V_RF32V, &[(&DS_3, 50)]).moves(4, DS).reads(&[EXEC]),
    op("ds_min_num_rtn_f64", "ds.min.rtn.f64", Ds, &[Atomic, Lds], WF64V_RI32V_RF64V, &[(&DS_3, 114)]).moves(8, DS).reads(&[EXEC]),
    op("ds_min_rtn_i32", "ds.min.rtn.i32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 37)]).moves(4, DS).reads(&[EXEC]),
    op("ds_min_rtn_i64", "ds.min.rtn.i64", Ds, &[Atomic, Lds], WS64V_RI32V_RS64V, &[(&DS_3, 101)]).moves(8, DS).reads(&[EXEC]),
    op("ds_min_rtn_u32", "ds.min.rtn.u32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 39)]).moves(4, DS).reads(&[EXEC]),
    op("ds_min_rtn_u64", "ds.min.rtn.u64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 103)]).moves(8, DS).reads(&[EXEC]),
    op("ds_min_u32", "ds.min.u32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 7)]).moves(4, DS).reads(&[EXEC]),
    op("ds_min_u64", "ds.min.u64", Ds, &[Atomic, Lds], RI32V_RI64V, &[(&DS_2, 71)]).moves(8, DS).reads(&[EXEC]),
    op("ds_mskor_b32", "ds.mskor.b32", Ds, &[Atomic, Lds], RI32V_RI32V_RI32V, &[(&DS_3A, 12)]).moves(4, DS).reads(&[EXEC]),
    op("ds_mskor_b64", "ds.mskor.b64", Ds, &[Atomic, Lds], RI32V_RI64V_RI64V, &[(&DS_3A, 76)]).moves(8, DS).reads(&[EXEC]),
    op("ds_mskor_rtn_b32", "ds.mskor.rtn.b32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V_RI32V, &[(&DS_4, 44)]).moves(4, DS).reads(&[EXEC]),
    op("ds_mskor_rtn_b64", "ds.mskor.rtn.b64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V_RI64V, &[(&DS_4, 108)]).moves(8, DS).reads(&[EXEC]),
    op("ds_nop", "ds.nop", Ds, &[], &[], &[(&DS_0, 20)]).moves(4, DS),
    op("ds_or_b32", "ds.or.b32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 10)]).moves(4, DS).reads(&[EXEC]),
    op("ds_or_b64", "ds.or.b64", Ds, &[Atomic, Lds], RI32V_RI64V, &[(&DS_2, 74)]).moves(8, DS).reads(&[EXEC]),
    op("ds_or_rtn_b32", "ds.or.rtn.b32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 42)]).moves(4, DS).reads(&[EXEC]),
    op("ds_or_rtn_b64", "ds.or.rtn.b64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 106)]).moves(8, DS).reads(&[EXEC]),
    op("ds_permute_b32", "ds.permute.b32", Ds, &[CrossLane], WI32V_RI32V_RI32V, &[(&DS_3, 178)]).moves(4, DS).reads(&[EXEC]),
    op("ds_pk_add_bf16", "ds.pk.add.bf16", Ds, &[Atomic, Lds], RI32V_RP32V, &[(&DS_2, 155)]).moves(4, DS).reads(&[EXEC]),
    op("ds_pk_add_f16", "ds.pk.add.f16", Ds, &[Atomic, Lds], RI32V_RP32V, &[(&DS_2, 154)]).moves(4, DS).reads(&[EXEC]),
    op("ds_pk_add_rtn_bf16", "ds.pk.add.rtn.bf16", Ds, &[Atomic, Lds], WP32V_RI32V_RP32V, &[(&DS_3, 171)]).moves(4, DS).reads(&[EXEC]),
    op("ds_pk_add_rtn_f16", "ds.pk.add.rtn.f16", Ds, &[Atomic, Lds], WP32V_RI32V_RP32V, &[(&DS_3, 170)]).moves(4, DS).reads(&[EXEC]),
    op("ds_rsub_rtn_u32", "ds.rsub.rtn.u32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 34)]).moves(4, DS).reads(&[EXEC]),
    op("ds_rsub_rtn_u64", "ds.rsub.rtn.u64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 98)]).moves(8, DS).reads(&[EXEC]),
    op("ds_rsub_u32", "ds.rsub.u32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 2)]).moves(4, DS).reads(&[EXEC]),
    op("ds_rsub_u64", "ds.rsub.u64", Ds, &[Atomic, Lds], RI32V_RI64V, &[(&DS_2, 66)]).moves(8, DS).reads(&[EXEC]),
    op("ds_store_2addr_b32", "ds.store.2addr.b32", Ds, &[Store, Lds], RI32V_RI32V_RI32V, &[(&DS_3B, 14)]).moves(4, DS).reads(&[EXEC]),
    op("ds_store_2addr_b64", "ds.store.2addr.b64", Ds, &[Store, Lds], RI32V_RI64V_RI64V, &[(&DS_3B, 78)]).moves(8, DS).reads(&[EXEC]),
    op("ds_store_2addr_stride64_b32", "ds.store.2addr.stride64.b32", Ds, &[Store, Lds, Stride64], RI32V_RI32V_RI32V, &[(&DS_3B, 15)]).moves(4, DS).reads(&[EXEC]),
    op("ds_store_2addr_stride64_b64", "ds.store.2addr.stride64.b64", Ds, &[Store, Lds, Stride64], RI32V_RI64V_RI64V, &[(&DS_3B, 79)]).moves(8, DS).reads(&[EXEC]),
    op("ds_store_addtid_b32", "ds.store.addtid.b32", Ds, &[Foreign, Store, Lds], RI32V, &[(&DS_1A, 176)]).moves(4, DS).reads(&[EXEC, M0]),
    op("ds_store_b128", "ds.store.b128", Ds, &[Store, Lds], RI32V_RI128V, &[(&DS_2, 223)]).moves(16, DS).reads(&[EXEC]),
    op("ds_store_b16", "ds.store.b16", Ds, &[Store, Lds], RI32V_RI16V, &[(&DS_2, 31)]).moves(2, DS).reads(&[EXEC]),
    op("ds_store_b16_d16_hi", "ds.store.d16.hi.b16", Ds, &[Store, Lds, Partial], RI32V_RP32V, &[(&DS_2, 161)]).moves(2, DS).reads(&[EXEC]),
    op("ds_store_b32", "ds.store.b32", Ds, &[Store, Lds], RI32V_RI32V, &[(&DS_2, 13)]).moves(4, DS).reads(&[EXEC]),
    op("ds_store_b64", "ds.store.b64", Ds, &[Store, Lds], RI32V_RI64V, &[(&DS_2, 77)]).moves(8, DS).reads(&[EXEC]),
    op("ds_store_b8", "ds.store.b8", Ds, &[Store, Lds], RI32V_RI8V, &[(&DS_2, 30)]).moves(1, DS).reads(&[EXEC]),
    op("ds_store_b8_d16_hi", "ds.store.d16.hi.b8", Ds, &[Store, Lds, Partial], RI32V_RP32V, &[(&DS_2, 160)]).moves(1, DS).reads(&[EXEC]),
    op("ds_store_b96", "ds.store.b96", Ds, &[Store, Lds], RI32V_RI96V, &[(&DS_2, 222)]).moves(12, DS).reads(&[EXEC]),
    op("ds_storexchg_2addr_rtn_b32", "ds.storexchg.2addr.rtn.b32", Ds, &[Atomic, Lds], WP64V_RI32V_RI32V_RI32V, &[(&DS_4A, 46)]).moves(4, DS).reads(&[EXEC]),
    op("ds_storexchg_2addr_rtn_b64", "ds.storexchg.2addr.rtn.b64", Ds, &[Atomic, Lds], WP128V_RI32V_RI64V_RI64V, &[(&DS_4A, 110)]).moves(8, DS).reads(&[EXEC]),
    op("ds_storexchg_2addr_stride64_rtn_b32", "ds.storexchg.2addr.stride64.rtn.b32", Ds, &[Atomic, Lds, Stride64], WP64V_RI32V_RI32V_RI32V, &[(&DS_4A, 47)]).moves(4, DS).reads(&[EXEC]),
    op("ds_storexchg_2addr_stride64_rtn_b64", "ds.storexchg.2addr.stride64.rtn.b64", Ds, &[Atomic, Lds, Stride64], WP128V_RI32V_RI64V_RI64V, &[(&DS_4A, 111)]).moves(8, DS).reads(&[EXEC]),
    op("ds_storexchg_rtn_b32", "ds.storexchg.rtn.b32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 45)]).moves(4, DS).reads(&[EXEC]),
    op("ds_storexchg_rtn_b64", "ds.storexchg.rtn.b64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 109)]).moves(8, DS).reads(&[EXEC]),
    op("ds_sub_clamp_rtn_u32", "ds.sub.clamp.rtn.u32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 169)]).moves(4, DS).reads(&[EXEC]),
    op("ds_sub_clamp_u32", "ds.sub.clamp.u32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 153)]).moves(4, DS).reads(&[EXEC]),
    op("ds_sub_rtn_u32", "ds.sub.rtn.u32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 33)]).moves(4, DS).reads(&[EXEC]),
    op("ds_sub_rtn_u64", "ds.sub.rtn.u64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 97)]).moves(8, DS).reads(&[EXEC]),
    op("ds_sub_u32", "ds.sub.u32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 1)]).moves(4, DS).reads(&[EXEC]),
    op("ds_sub_u64", "ds.sub.u64", Ds, &[Atomic, Lds], RI32V_RI64V, &[(&DS_2, 65)]).moves(8, DS).reads(&[EXEC]),
    op("ds_swizzle_b32", "ds.swizzle.b32", Ds, &[CrossLane], WI32V_RI32V, &[(&DS_2B, 53)]).moves(4, DS).reads(&[EXEC]),
    op("ds_xor_b32", "ds.xor.b32", Ds, &[Atomic, Lds], RI32V_RI32V, &[(&DS_2, 11)]).moves(4, DS).reads(&[EXEC]),
    op("ds_xor_b64", "ds.xor.b64", Ds, &[Atomic, Lds], RI32V_RI64V, &[(&DS_2, 75)]).moves(8, DS).reads(&[EXEC]),
    op("ds_xor_rtn_b32", "ds.xor.rtn.b32", Ds, &[Atomic, Lds], WI32V_RI32V_RI32V, &[(&DS_3, 43)]).moves(4, DS).reads(&[EXEC]),
    op("ds_xor_rtn_b64", "ds.xor.rtn.b64", Ds, &[Atomic, Lds], WI64V_RI32V_RI64V, &[(&DS_3, 107)]).moves(8, DS).reads(&[EXEC]),
    op("flat_atomic_add_f32", "flat.atomic.add.f32", Vmem, &[Foreign, Atomic, FloatAtomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 86)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_add_f32", "flat.atomic.add.f32", Vmem, &[Foreign, Atomic, FloatAtomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 86)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_add_u32", "flat.atomic.add.u32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 53)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_add_u32", "flat.atomic.add.u32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 53)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_add_u64", "flat.atomic.add.u64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 67)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_add_u64", "flat.atomic.add.u64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 67)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_and_b32", "flat.atomic.and.b32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 60)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_and_b32", "flat.atomic.and.b32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 60)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_and_b64", "flat.atomic.and.b64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 73)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_and_b64", "flat.atomic.and.b64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 73)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_cmpswap_b32", "flat.atomic.cmpswap.b32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 52)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_cmpswap_b32", "flat.atomic.cmpswap.b32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI64V, &[(&VFLAT_3, 52)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_cmpswap_b64", "flat.atomic.cmpswap.b64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI128V, &[(&VFLAT_2, 66)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_cmpswap_b64", "flat.atomic.cmpswap.b64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI128V, &[(&VFLAT_3, 66)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_cond_sub_u32", "flat.atomic.cond.sub.u32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 80)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_cond_sub_u32", "flat.atomic.cond.sub.u32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 80)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_dec_u32", "flat.atomic.dec.u32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 64)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_dec_u32", "flat.atomic.dec.u32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 64)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_dec_u64", "flat.atomic.dec.u64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 77)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_dec_u64", "flat.atomic.dec.u64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 77)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_inc_u32", "flat.atomic.inc.u32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 63)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_inc_u32", "flat.atomic.inc.u32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 63)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_inc_u64", "flat.atomic.inc.u64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 76)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_inc_u64", "flat.atomic.inc.u64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 76)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_max_i32", "flat.atomic.max.i32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 58)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_max_i32", "flat.atomic.max.i32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 58)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_max_i64", "flat.atomic.max.i64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 71)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_max_i64", "flat.atomic.max.i64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 71)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_max_num_f32", "flat.atomic.max.f32", Vmem, &[Foreign, Atomic, FloatAtomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 82)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_max_num_f32", "flat.atomic.max.f32", Vmem, &[Foreign, Atomic, FloatAtomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 82)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_max_u32", "flat.atomic.max.u32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 59)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_max_u32", "flat.atomic.max.u32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 59)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_max_u64", "flat.atomic.max.u64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 72)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_max_u64", "flat.atomic.max.u64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 72)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_min_i32", "flat.atomic.min.i32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 56)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_min_i32", "flat.atomic.min.i32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 56)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_min_i64", "flat.atomic.min.i64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 69)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_min_i64", "flat.atomic.min.i64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 69)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_min_num_f32", "flat.atomic.min.f32", Vmem, &[Foreign, Atomic, FloatAtomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 81)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_min_num_f32", "flat.atomic.min.f32", Vmem, &[Foreign, Atomic, FloatAtomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 81)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_min_u32", "flat.atomic.min.u32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 57)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_min_u32", "flat.atomic.min.u32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 57)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_min_u64", "flat.atomic.min.u64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 70)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_min_u64", "flat.atomic.min.u64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 70)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_or_b32", "flat.atomic.or.b32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 61)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_or_b32", "flat.atomic.or.b32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 61)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_or_b64", "flat.atomic.or.b64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 74)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_or_b64", "flat.atomic.or.b64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 74)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_pk_add_bf16", "flat.atomic.pk.add.bf16", Vmem, &[Foreign, Atomic, FloatAtomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 90)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_pk_add_bf16", "flat.atomic.pk.add.bf16", Vmem, &[Foreign, Atomic, FloatAtomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 90)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_pk_add_f16", "flat.atomic.pk.add.f16", Vmem, &[Foreign, Atomic, FloatAtomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 89)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_pk_add_f16", "flat.atomic.pk.add.f16", Vmem, &[Foreign, Atomic, FloatAtomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 89)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_sub_clamp_u32", "flat.atomic.sub.clamp.u32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 55)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_sub_clamp_u32", "flat.atomic.sub.clamp.u32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 55)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_sub_u32", "flat.atomic.sub.u32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 54)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_sub_u32", "flat.atomic.sub.u32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 54)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_sub_u64", "flat.atomic.sub.u64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 68)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_sub_u64", "flat.atomic.sub.u64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 68)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_swap_b32", "flat.atomic.swap.b32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 51)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_swap_b32", "flat.atomic.swap.b32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 51)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_swap_b64", "flat.atomic.swap.b64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 65)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_swap_b64", "flat.atomic.swap.b64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 65)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_xor_b32", "flat.atomic.xor.b32", Vmem, &[Foreign, Atomic, Flat], RI64V_RI32V, &[(&VFLAT_2, 62)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_xor_b32", "flat.atomic.xor.b32", Vmem, &[Foreign, Atomic, Flat], WI32V_RI64V_RI32V, &[(&VFLAT_3, 62)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_atomic_xor_b64", "flat.atomic.xor.b64", Vmem, &[Foreign, Atomic, Flat], RI64V_RI64V, &[(&VFLAT_2, 75)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_atomic_xor_b64", "flat.atomic.xor.b64", Vmem, &[Foreign, Atomic, Flat], WI64V_RI64V_RI64V, &[(&VFLAT_3, 75)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_b128", "flat.load.b128", Vmem, &[Foreign, Load, Flat], WI128V_RI64V, &[(&VFLAT_2A, 23)]).moves(16, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_b32", "flat.load.b32", Vmem, &[Foreign, Load, Flat], WI32V_RI64V, &[(&VFLAT_2A, 20)]).moves(4, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_b64", "flat.load.b64", Vmem, &[Foreign, Load, Flat], WI64V_RI64V, &[(&VFLAT_2A, 21)]).moves(8, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_b96", "flat.load.b96", Vmem, &[Foreign, Load, Flat], WI96V_RI64V, &[(&VFLAT_2A, 22)]).moves(12, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_d16_b16", "flat.load.d16.b16", Vmem, &[Foreign, Load, Flat, Partial], WI32V_RI64V, &[(&VFLAT_2A, 32)]).moves(2, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_d16_hi_b16", "flat.load.d16.hi.b16", Vmem, &[Foreign, Load, Flat, Partial], WI32V_RI64V, &[(&VFLAT_2A, 35)]).moves(2, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_d16_hi_i8", "flat.load.d16.hi.i8", Vmem, &[Foreign, Load, Flat, Partial], WI32V_RI64V, &[(&VFLAT_2A, 34)]).moves(1, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_d16_hi_u8", "flat.load.d16.hi.u8", Vmem, &[Foreign, Load, Flat, Partial], WI32V_RI64V, &[(&VFLAT_2A, 33)]).moves(1, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_d16_i8", "flat.load.d16.i8", Vmem, &[Foreign, Load, Flat, Partial], WI32V_RI64V, &[(&VFLAT_2A, 31)]).moves(1, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_d16_u8", "flat.load.d16.u8", Vmem, &[Foreign, Load, Flat, Partial], WI32V_RI64V, &[(&VFLAT_2A, 30)]).moves(1, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_i16", "flat.load.i16", Vmem, &[Foreign, Load, Flat], WI32V_RI64V, &[(&VFLAT_2A, 19)]).moves(2, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_i8", "flat.load.i8", Vmem, &[Foreign, Load, Flat], WI32V_RI64V, &[(&VFLAT_2A, 17)]).moves(1, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_u16", "flat.load.u16", Vmem, &[Foreign, Load, Flat], WI32V_RI64V, &[(&VFLAT_2A, 18)]).moves(2, LOAD).also(DS).reads(&[EXEC]),
    op("flat_load_u8", "flat.load.u8", Vmem, &[Foreign, Load, Flat], WI32V_RI64V, &[(&VFLAT_2A, 16)]).moves(1, LOAD).also(DS).reads(&[EXEC]),
    op("flat_store_b128", "flat.store.b128", Vmem, &[Foreign, Store, Flat], RI64V_RI128V, &[(&VFLAT_2B, 29)]).moves(16, STORE).also(DS).reads(&[EXEC]),
    op("flat_store_b16", "flat.store.b16", Vmem, &[Foreign, Store, Flat], RI64V_RI32V, &[(&VFLAT_2B, 25)]).moves(2, STORE).also(DS).reads(&[EXEC]),
    op("flat_store_b32", "flat.store.b32", Vmem, &[Foreign, Store, Flat], RI64V_RI32V, &[(&VFLAT_2B, 26)]).moves(4, STORE).also(DS).reads(&[EXEC]),
    op("flat_store_b64", "flat.store.b64", Vmem, &[Foreign, Store, Flat], RI64V_RI64V, &[(&VFLAT_2B, 27)]).moves(8, STORE).also(DS).reads(&[EXEC]),
    op("flat_store_b8", "flat.store.b8", Vmem, &[Foreign, Store, Flat], RI64V_RI32V, &[(&VFLAT_2B, 24)]).moves(1, STORE).also(DS).reads(&[EXEC]),
    op("flat_store_b96", "flat.store.b96", Vmem, &[Foreign, Store, Flat], RI64V_RI96V, &[(&VFLAT_2B, 28)]).moves(12, STORE).also(DS).reads(&[EXEC]),
    op("flat_store_d16_hi_b16", "flat.store.d16.hi.b16", Vmem, &[Foreign, Store, Flat, Partial], RI64V_RI32V, &[(&VFLAT_2B, 37)]).moves(2, STORE).also(DS).reads(&[EXEC]),
    op("flat_store_d16_hi_b8", "flat.store.d16.hi.b8", Vmem, &[Foreign, Store, Flat, Partial], RI64V_RI32V, &[(&VFLAT_2B, 36)]).moves(1, STORE).also(DS).reads(&[EXEC]),
    op("global_atomic_add_f32", "global.atomic.add.f32", Vmem, &[Atomic, FloatAtomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 86)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_add_f32", "global.atomic.add.f32", Vmem, &[Atomic, FloatAtomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 86)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_add_u32", "global.atomic.add.u32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 53)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_add_u32", "global.atomic.add.u32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 53)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_add_u64", "global.atomic.add.u64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 67)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_add_u64", "global.atomic.add.u64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 67)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_and_b32", "global.atomic.and.b32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 60)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_and_b32", "global.atomic.and.b32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 60)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_and_b64", "global.atomic.and.b64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 73)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_and_b64", "global.atomic.and.b64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 73)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_cmpswap_b32", "global.atomic.cmpswap.b32", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 52)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_cmpswap_b32", "global.atomic.cmpswap.b32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 52)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_cmpswap_b64", "global.atomic.cmpswap.b64", Vmem, &[Atomic, Flat], RI64V2_RI128V_RI64SO, &[(&VGLOBAL_3, 66)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_cmpswap_b64", "global.atomic.cmpswap.b64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI128V_RI64SO, &[(&VGLOBAL_4, 66)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_cond_sub_u32", "global.atomic.cond.sub.u32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 80)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_cond_sub_u32", "global.atomic.cond.sub.u32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 80)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_dec_u32", "global.atomic.dec.u32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 64)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_dec_u32", "global.atomic.dec.u32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 64)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_dec_u64", "global.atomic.dec.u64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 77)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_dec_u64", "global.atomic.dec.u64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 77)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_inc_u32", "global.atomic.inc.u32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 63)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_inc_u32", "global.atomic.inc.u32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 63)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_inc_u64", "global.atomic.inc.u64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 76)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_inc_u64", "global.atomic.inc.u64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 76)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_max_i32", "global.atomic.max.i32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 58)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_max_i32", "global.atomic.max.i32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 58)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_max_i64", "global.atomic.max.i64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 71)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_max_i64", "global.atomic.max.i64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 71)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_max_num_f32", "global.atomic.max.f32", Vmem, &[Atomic, FloatAtomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 82)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_max_num_f32", "global.atomic.max.f32", Vmem, &[Atomic, FloatAtomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 82)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_max_u32", "global.atomic.max.u32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 59)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_max_u32", "global.atomic.max.u32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 59)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_max_u64", "global.atomic.max.u64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 72)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_max_u64", "global.atomic.max.u64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 72)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_min_i32", "global.atomic.min.i32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 56)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_min_i32", "global.atomic.min.i32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 56)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_min_i64", "global.atomic.min.i64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 69)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_min_i64", "global.atomic.min.i64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 69)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_min_num_f32", "global.atomic.min.f32", Vmem, &[Atomic, FloatAtomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 81)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_min_num_f32", "global.atomic.min.f32", Vmem, &[Atomic, FloatAtomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 81)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_min_u32", "global.atomic.min.u32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 57)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_min_u32", "global.atomic.min.u32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 57)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_min_u64", "global.atomic.min.u64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 70)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_min_u64", "global.atomic.min.u64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 70)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_or_b32", "global.atomic.or.b32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 61)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_or_b32", "global.atomic.or.b32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 61)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_or_b64", "global.atomic.or.b64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 74)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_or_b64", "global.atomic.or.b64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 74)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_ordered_add_b64", "global.atomic.ordered.add.b64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 115)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_ordered_add_b64", "global.atomic.ordered.add.b64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 115)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_pk_add_bf16", "global.atomic.pk.add.bf16", Vmem, &[Atomic, FloatAtomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 90)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_pk_add_bf16", "global.atomic.pk.add.bf16", Vmem, &[Atomic, FloatAtomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 90)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_pk_add_f16", "global.atomic.pk.add.f16", Vmem, &[Atomic, FloatAtomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 89)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_pk_add_f16", "global.atomic.pk.add.f16", Vmem, &[Atomic, FloatAtomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 89)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_sub_clamp_u32", "global.atomic.sub.clamp.u32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 55)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_sub_clamp_u32", "global.atomic.sub.clamp.u32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 55)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_sub_u32", "global.atomic.sub.u32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 54)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_sub_u32", "global.atomic.sub.u32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 54)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_sub_u64", "global.atomic.sub.u64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 68)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_sub_u64", "global.atomic.sub.u64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 68)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_swap_b32", "global.atomic.swap.b32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 51)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_swap_b32", "global.atomic.swap.b32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 51)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_swap_b64", "global.atomic.swap.b64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 65)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_swap_b64", "global.atomic.swap.b64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 65)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_atomic_xor_b32", "global.atomic.xor.b32", Vmem, &[Atomic, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3, 62)]).moves(4, STORE).reads(&[EXEC]),
    op("global_atomic_xor_b32", "global.atomic.xor.b32", Vmem, &[Atomic, Flat], WI32V_RI64V3_RI32V_RI64SO, &[(&VGLOBAL_4, 62)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_atomic_xor_b64", "global.atomic.xor.b64", Vmem, &[Atomic, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3, 75)]).moves(8, STORE).reads(&[EXEC]),
    op("global_atomic_xor_b64", "global.atomic.xor.b64", Vmem, &[Atomic, Flat], WI64V_RI64V3_RI64V_RI64SO, &[(&VGLOBAL_4, 75)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_inv", "global.inv", Vmem, &[Flat], &[], &[(&VGLOBAL_0, 43)]).moves(4, LOAD),
    op("global_load_addtid_b32", "global.load.addtid.b32", Vmem, &[Foreign, Load, Flat], WI32V_RI64SO, &[(&VGLOBAL_2, 40)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_load_b128", "global.load.b128", Vmem, &[Load, Flat], WI128V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 23)]).moves(16, LOAD).reads(&[EXEC]),
    op("global_load_b32", "global.load.b32", Vmem, &[Load, Flat], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 20)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_load_b64", "global.load.b64", Vmem, &[Load, Flat], WI64V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 21)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_load_b96", "global.load.b96", Vmem, &[Load, Flat], WI96V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 22)]).moves(12, LOAD).reads(&[EXEC]),
    op("global_load_block", "global.load.block", Vmem, &[Load, Flat], WI1024V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 83)]).moves(4, LOAD).reads(&[EXEC]),
    op("global_load_d16_b16", "global.load.d16.b16", Vmem, &[Load, Flat, Partial], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 32)]).moves(2, LOAD).reads(&[EXEC]),
    op("global_load_d16_hi_b16", "global.load.d16.hi.b16", Vmem, &[Load, Flat, Partial], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 35)]).moves(2, LOAD).reads(&[EXEC]),
    op("global_load_d16_hi_i8", "global.load.d16.hi.i8", Vmem, &[Load, Flat, Partial], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 34)]).moves(1, LOAD).reads(&[EXEC]),
    op("global_load_d16_hi_u8", "global.load.d16.hi.u8", Vmem, &[Load, Flat, Partial], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 33)]).moves(1, LOAD).reads(&[EXEC]),
    op("global_load_d16_i8", "global.load.d16.i8", Vmem, &[Load, Flat, Partial], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 31)]).moves(1, LOAD).reads(&[EXEC]),
    op("global_load_d16_u8", "global.load.d16.u8", Vmem, &[Load, Flat, Partial], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 30)]).moves(1, LOAD).reads(&[EXEC]),
    op("global_load_i16", "global.load.i16", Vmem, &[Load, Flat], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 19)]).moves(2, LOAD).reads(&[EXEC]),
    op("global_load_i8", "global.load.i8", Vmem, &[Load, Flat], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 17)]).moves(1, LOAD).reads(&[EXEC]),
    op("global_load_tr_b128", "global.load.tr.b128", Vmem, &[Load, Flat], WI128V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 87)]).moves(16, LOAD).reads(&[EXEC]),
    op("global_load_tr_b64", "global.load.tr.b64", Vmem, &[Load, Flat], WI64V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 88)]).moves(8, LOAD).reads(&[EXEC]),
    op("global_load_u16", "global.load.u16", Vmem, &[Load, Flat], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 18)]).moves(2, LOAD).reads(&[EXEC]),
    op("global_load_u8", "global.load.u8", Vmem, &[Load, Flat], WI32V_RI64V2_RI64SO, &[(&VGLOBAL_3A, 16)]).moves(1, LOAD).reads(&[EXEC]),
    op("global_store_addtid_b32", "global.store.addtid.b32", Vmem, &[Foreign, Store, Flat], RI32V_RI64SO, &[(&VGLOBAL_2A, 41)]).moves(4, STORE).reads(&[EXEC]),
    op("global_store_b128", "global.store.b128", Vmem, &[Store, Flat], RI64V2_RI128V_RI64SO, &[(&VGLOBAL_3B, 29)]).moves(16, STORE).reads(&[EXEC]),
    op("global_store_b16", "global.store.b16", Vmem, &[Store, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3B, 25)]).moves(2, STORE).reads(&[EXEC]),
    op("global_store_b32", "global.store.b32", Vmem, &[Store, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3B, 26)]).moves(4, STORE).reads(&[EXEC]),
    op("global_store_b64", "global.store.b64", Vmem, &[Store, Flat], RI64V2_RI64V_RI64SO, &[(&VGLOBAL_3B, 27)]).moves(8, STORE).reads(&[EXEC]),
    op("global_store_b8", "global.store.b8", Vmem, &[Store, Flat], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3B, 24)]).moves(1, STORE).reads(&[EXEC]),
    op("global_store_b96", "global.store.b96", Vmem, &[Store, Flat], RI64V2_RI96V_RI64SO, &[(&VGLOBAL_3B, 28)]).moves(12, STORE).reads(&[EXEC]),
    op("global_store_block", "global.store.block", Vmem, &[Store, Flat], RI64V2_RI1024V_RI64SO, &[(&VGLOBAL_3B, 84)]).moves(4, STORE).reads(&[EXEC]),
    op("global_store_d16_hi_b16", "global.store.d16.hi.b16", Vmem, &[Store, Flat, Partial], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3B, 37)]).moves(2, STORE).reads(&[EXEC]),
    op("global_store_d16_hi_b8", "global.store.d16.hi.b8", Vmem, &[Store, Flat, Partial], RI64V2_RI32V_RI64SO, &[(&VGLOBAL_3B, 36)]).moves(1, STORE).reads(&[EXEC]),
    op("global_wb", "global.wb", Vmem, &[Flat], &[], &[(&VGLOBAL_0A, 44)]).moves(4, STORE),
    op("global_wbinv", "global.wbinv", Vmem, &[Flat], &[], &[(&VGLOBAL_0A, 79)]).moves(4, STORE),
    op("s_abs_i32", "s.abs.i32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 21)]).writes(&[SCC]),
    op("s_absdiff_i32", "s.absdiff.i32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 6)]).writes(&[SCC]),
    op("s_add_co_ci_u32", "s.addc.u32", Salu, &[SccCarry, SccCarryIn], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 4)]).reads(&[SCC]).writes(&[SCC]),
    op("s_add_co_i32", "s.add.co.i32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 2)]).writes(&[SCC]),
    op("s_add_co_u32", "s.add.u32", Salu, &[SccCarry], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 0)]).calc(Add, [At(1), At(2), Just(0)]).writes(&[SCC]),
    op("s_add_f16", "s.add.f16", Salu, &[], WF16S_RF16SCK_RF16SCK, &[(&SOP2_3, 73)]),
    op("s_add_f32", "s.add.f32", Salu, &[], WF32S_RF32SCK_RF32SCK, &[(&SOP2_3, 64)]),
    op("s_add_nc_u64", "s.add.nc.u64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 83)]),
    op("s_addk_co_i32", "s.addk.co.i32", Salu, &[], RWI32S_RI16I, &[(&SOPK_2, 15)]).writes(&[SCC]),
    op("s_alloc_vgpr", "s.alloc.vgpr", Salu, &[Foreign], RI32SCK, &[(&SOP1_1, 83)]).writes(&[SCC]),
    op("s_and_b32", "s.and.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 22)]).calc(AndOr, [At(1), At(2), Just(0)]).writes(&[SCC]),
    op("s_and_b64", "s.and.b64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 23)]).calc(Masks, [Just(0), Just(0), Just(0)]).writes(&[SCC]),
    op("s_and_not0_saveexec_b32", "s.and.not0.saveexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 44)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_and_not0_saveexec_b64", "s.and.not0.saveexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 45)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_and_not0_wrexec_b32", "s.and.not0.wrexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 52)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_and_not0_wrexec_b64", "s.and.not0.wrexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 53)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_and_not1_b32", "s.andn2.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 34)]).writes(&[SCC]),
    op("s_and_not1_b64", "s.andn2.b64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 35)]).writes(&[SCC]),
    op("s_and_not1_saveexec_b32", "s.andn2.saveexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 48)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_and_not1_saveexec_b64", "s.andn2.saveexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 49)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_and_not1_wrexec_b32", "s.andn2.wrexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 54)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_and_not1_wrexec_b64", "s.andn2.wrexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 55)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_and_saveexec_b32", "s.and.saveexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 32)]).calc(Masks, [Just(0), Just(0), Just(0)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_and_saveexec_b64", "s.and.saveexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 33)]).calc(Masks, [Just(0), Just(0), Just(0)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_ashr_i32", "s.ashr.i32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 12)]).writes(&[SCC]),
    op("s_ashr_i64", "s.ashr.i64", Salu, &[], WS64S_RS64SCK_RI32SCK, &[(&SOP2_3, 13)]).writes(&[SCC]),
    op("s_atc_probe", "s.atc.probe", Salu, &[Foreign], RI8I_RI64S_RI32SI, &[(&SMEM_3, 34), (&SMEM_3A, 34)]),
    op("s_atc_probe_buffer", "s.atc.probe.buffer", Salu, &[Foreign], RI8I_RI128S_RI32SI, &[(&SMEM_3, 35), (&SMEM_3A, 35)]),
    op("s_barrier_signal", "s.barrier.signal", Salu, &[], RI320C, &[(&SOP1_1, 78)]),
    op("s_barrier_signal_isfirst", "s.barrier.signal.isfirst", Salu, &[], RI320C, &[(&SOP1_1, 79)]).writes(&[SCC]),
    op("s_barrier_wait", "s.barrier.wait", Salu, &[Barrier], RI16I, &[(&SOPP_1, 20)]),
    op("s_bcnt0_i32_b32", "s.bcnt0.i32.b32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 22)]).writes(&[SCC]),
    op("s_bcnt0_i32_b64", "s.bcnt0.i32.b64", Salu, &[], WI32S_RI64SCK, &[(&SOP1_2, 23)]).writes(&[SCC]),
    op("s_bcnt1_i32_b32", "s.bcnt1.i32.b32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 24)]).writes(&[SCC]),
    op("s_bcnt1_i32_b64", "s.bcnt1.i32.b64", Salu, &[], WI32S_RI64SCK, &[(&SOP1_2, 25)]).writes(&[SCC]),
    op("s_bfe_i32", "s.bfe.i32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 39)]).writes(&[SCC]),
    op("s_bfe_i64", "s.bfe.i64", Salu, &[], WS64S_RS64SCK_RI32SCK, &[(&SOP2_3, 41)]).writes(&[SCC]),
    op("s_bfe_u32", "s.bfe.u32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 38)]).calc(PackedBits, [At(1), At(2), Just(0)]).writes(&[SCC]),
    op("s_bfe_u64", "s.bfe.u64", Salu, &[], WI64S_RI64SCK_RI32SCK, &[(&SOP2_3, 40)]).writes(&[SCC]),
    op("s_bfm_b32", "s.bfm.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 42)]),
    op("s_bfm_b64", "s.bfm.b64", Salu, &[], WI64S_RI32SCK_RI32SCK, &[(&SOP2_3, 43)]),
    op("s_bitcmp0_b32", "s.bitcmp0.b32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 12)]).writes(&[SCC]),
    op("s_bitcmp0_b64", "s.bitcmp0.b64", Salu, &[SccCompare], RI64SCK_RI32SCK, &[(&SOPC_2, 14)]).writes(&[SCC]),
    op("s_bitcmp1_b32", "s.bitcmp1.b32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 13)]).writes(&[SCC]),
    op("s_bitcmp1_b64", "s.bitcmp1.b64", Salu, &[SccCompare], RI64SCK_RI32SCK, &[(&SOPC_2, 15)]).writes(&[SCC]),
    op("s_bitreplicate_b64_b32", "s.bitreplicate.b64.b32", Salu, &[], WI64S_RI32SCK, &[(&SOP1_2, 20)]),
    op("s_bitset0_b32", "s.bitset0.b32", Salu, &[], RWI32S_RI32SCK, &[(&SOP1_2, 16)]),
    op("s_bitset0_b64", "s.bitset0.b64", Salu, &[], RWI64S_RI32SCK, &[(&SOP1_2, 17)]),
    op("s_bitset1_b32", "s.bitset1.b32", Salu, &[], RWI32S_RI32SCK, &[(&SOP1_2, 18)]),
    op("s_bitset1_b64", "s.bitset1.b64", Salu, &[], RWI64S_RI32SCK, &[(&SOP1_2, 19)]),
    op("s_branch", "s.branch", Salu, &[Branch, Always], RI16L, &[(&SOPP_1A, 32)]),
    op("s_brev_b32", "s.brev.b32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 4)]),
    op("s_brev_b64", "s.brev.b64", Salu, &[], WI64S_RI64SCK, &[(&SOP1_2, 5)]),
    op("s_buffer_load_b128", "s.buffer.load.b128", Smem, &[Load, ByDescriptor, Unordered], WI128S_RI128S_RI32SI, &[(&SMEM_3B, 18), (&SMEM_3C, 18)]).moves(16, KM),
    op("s_buffer_load_b256", "s.buffer.load.b256", Smem, &[Load, ByDescriptor, Unordered], WI256S_RI128S_RI32SI, &[(&SMEM_3B, 19), (&SMEM_3C, 19)]).moves(32, KM),
    op("s_buffer_load_b32", "s.buffer.load.b32", Smem, &[Load, ByDescriptor, Unordered], WI32S_RI128S_RI32SI, &[(&SMEM_3B, 16), (&SMEM_3C, 16)]).moves(4, KM),
    op("s_buffer_load_b512", "s.buffer.load.b512", Smem, &[Load, ByDescriptor, Unordered], WI512S_RI128S_RI32SI, &[(&SMEM_3B, 20), (&SMEM_3C, 20)]).moves(64, KM),
    op("s_buffer_load_b64", "s.buffer.load.b64", Smem, &[Load, ByDescriptor, Unordered], WI64S_RI128S_RI32SI, &[(&SMEM_3B, 17), (&SMEM_3C, 17)]).moves(8, KM),
    op("s_buffer_load_b96", "s.buffer.load.b96", Smem, &[Load, ByDescriptor, Unordered], WI96S_RI128S_RI32SI, &[(&SMEM_3B, 21), (&SMEM_3C, 21)]).moves(12, KM),
    op("s_buffer_load_i16", "s.buffer.load.i16", Smem, &[Load, ByDescriptor, Unordered], WI32S_RI128S_RI32SI, &[(&SMEM_3B, 26), (&SMEM_3C, 26)]).moves(2, KM),
    op("s_buffer_load_i8", "s.buffer.load.i8", Smem, &[Load, ByDescriptor, Unordered], WI32S_RI128S_RI32SI, &[(&SMEM_3B, 24), (&SMEM_3C, 24)]).moves(1, KM),
    op("s_buffer_load_u16", "s.buffer.load.u16", Smem, &[Load, ByDescriptor, Unordered], WI32S_RI128S_RI32SI, &[(&SMEM_3B, 27), (&SMEM_3C, 27)]).moves(2, KM),
    op("s_buffer_load_u8", "s.buffer.load.u8", Smem, &[Load, ByDescriptor, Unordered], WI32S_RI128S_RI32SI, &[(&SMEM_3B, 25), (&SMEM_3C, 25)]).moves(1, KM),
    op("s_buffer_prefetch_data", "s.buffer.prefetch.data", Smem, &[ByDescriptor], RI128S_RI32I_RI32SZ_RI32I, &[(&SMEM_4, 39)]).moves(4, KM),
    op("s_call_b64", "s.call.b64", Salu, &[Foreign, Branch], WI64S_RI16L, &[(&SOPK_2A, 20)]),
    op("s_cbranch_execnz", "s.cbranch.execnz", Salu, &[Branch], RI16L, &[(&SOPP_1A, 38)]).reads(&[EXEC]),
    op("s_cbranch_execz", "s.cbranch.execz", Salu, &[Branch, IfZero], RI16L, &[(&SOPP_1A, 37)]).reads(&[EXEC]),
    op("s_cbranch_scc0", "s.cbranch.scc0", Salu, &[Branch, IfZero], RI16L, &[(&SOPP_1A, 33)]).reads(&[SCC]),
    op("s_cbranch_scc1", "s.cbranch.scc1", Salu, &[Branch], RI16L, &[(&SOPP_1A, 34)]).reads(&[SCC]),
    op("s_cbranch_vccnz", "s.cbranch.vccnz", Salu, &[Branch], RI16L, &[(&SOPP_1A, 36)]).reads(&[MASK]),
    op("s_cbranch_vccz", "s.cbranch.vccz", Salu, &[Branch, IfZero], RI16L, &[(&SOPP_1A, 35)]).reads(&[MASK]),
    op("s_ceil_f16", "s.ceil.f16", Salu, &[], WF16S_RF16SCK, &[(&SOP1_2, 107)]),
    op("s_ceil_f32", "s.ceil.f32", Salu, &[], WF32S_RF32SCK, &[(&SOP1_2, 96)]),
    op("s_clause", "s.clause", Salu, &[Foreign, Clause], RI16I, &[(&SOPP_1, 5)]),
    op("s_cls_i32", "s.cls.i32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 12)]),
    op("s_cls_i32_i64", "s.cls.i32.i64", Salu, &[], WI32S_RS64SCK, &[(&SOP1_2, 13)]),
    op("s_clz_i32_u32", "s.clz.i32.u32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 10)]),
    op("s_clz_i32_u64", "s.clz.i32.u64", Salu, &[], WI32S_RI64SCK, &[(&SOP1_2, 11)]),
    op("s_cmov_b32", "s.cmov.b32", Salu, &[], RWI32S_RI32SCK, &[(&SOP1_2, 2)]).reads(&[SCC]),
    op("s_cmov_b64", "s.cmov.b64", Salu, &[], RWI64S_RI64SCK, &[(&SOP1_2, 3)]).reads(&[SCC]),
    op("s_cmovk_i32", "s.cmovk.i32", Salu, &[], RWI32S_RI16I, &[(&SOPK_2, 2)]).reads(&[SCC]),
    op("s_cmp_eq_f16", "s.cmp.eq.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 82)]).writes(&[SCC]),
    op("s_cmp_eq_f32", "s.cmp.eq.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 66)]).writes(&[SCC]),
    op("s_cmp_eq_i32", "s.cmp.eq.i32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 0)]).calc(Equal(TOP / 2), [At(0), At(1), Just(0)]).writes(&[SCC]),
    op("s_cmp_eq_u32", "s.cmp.eq.u32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 6)]).calc(Equal(TOP), [At(0), At(1), Just(0)]).writes(&[SCC]),
    op("s_cmp_eq_u64", "s.cmp.eq.u64", Salu, &[SccCompare], RI64SCK_RI64SCK, &[(&SOPC_2, 16)]).writes(&[SCC]),
    op("s_cmp_ge_f16", "s.cmp.ge.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 86)]).writes(&[SCC]),
    op("s_cmp_ge_f32", "s.cmp.ge.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 70)]).writes(&[SCC]),
    op("s_cmp_ge_i32", "s.cmp.ge.i32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 3)]).calc(LessEqual(TOP / 2), [At(1), At(0), Just(0)]).writes(&[SCC]),
    op("s_cmp_ge_u32", "s.cmp.ge.u32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 9)]).calc(LessEqual(TOP), [At(1), At(0), Just(0)]).writes(&[SCC]),
    op("s_cmp_gt_f16", "s.cmp.gt.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 84)]).writes(&[SCC]),
    op("s_cmp_gt_f32", "s.cmp.gt.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 68)]).writes(&[SCC]),
    op("s_cmp_gt_i32", "s.cmp.gt.i32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 2)]).calc(Less(TOP / 2), [At(1), At(0), Just(0)]).writes(&[SCC]),
    op("s_cmp_gt_u32", "s.cmp.gt.u32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 8)]).calc(Less(TOP), [At(1), At(0), Just(0)]).writes(&[SCC]),
    op("s_cmp_le_f16", "s.cmp.le.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 83)]).writes(&[SCC]),
    op("s_cmp_le_f32", "s.cmp.le.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 67)]).writes(&[SCC]),
    op("s_cmp_le_i32", "s.cmp.le.i32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 5)]).calc(LessEqual(TOP / 2), [At(0), At(1), Just(0)]).writes(&[SCC]),
    op("s_cmp_le_u32", "s.cmp.le.u32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 11)]).calc(LessEqual(TOP), [At(0), At(1), Just(0)]).writes(&[SCC]),
    op("s_cmp_lg_f16", "s.cmp.lg.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 85)]).writes(&[SCC]),
    op("s_cmp_lg_f32", "s.cmp.lg.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 69)]).writes(&[SCC]),
    op("s_cmp_lg_i32", "s.cmp.lg.i32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 1)]).calc(Unequal(TOP / 2), [At(0), At(1), Just(0)]).writes(&[SCC]),
    op("s_cmp_lg_u32", "s.cmp.lg.u32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 7)]).calc(Unequal(TOP), [At(0), At(1), Just(0)]).writes(&[SCC]),
    op("s_cmp_lg_u64", "s.cmp.lg.u64", Salu, &[SccCompare], RI64SCK_RI64SCK, &[(&SOPC_2, 17)]).writes(&[SCC]),
    op("s_cmp_lt_f16", "s.cmp.lt.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 81)]).writes(&[SCC]),
    op("s_cmp_lt_f32", "s.cmp.lt.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 65)]).writes(&[SCC]),
    op("s_cmp_lt_i32", "s.cmp.lt.i32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 4)]).calc(Less(TOP / 2), [At(0), At(1), Just(0)]).writes(&[SCC]),
    op("s_cmp_lt_u32", "s.cmp.lt.u32", Salu, &[SccCompare], RI32SCK_RI32SCK, &[(&SOPC_2, 10)]).calc(Less(TOP), [At(0), At(1), Just(0)]).writes(&[SCC]),
    op("s_cmp_neq_f16", "s.cmp.neq.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 93)]).writes(&[SCC]),
    op("s_cmp_neq_f32", "s.cmp.neq.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 77)]).writes(&[SCC]),
    op("s_cmp_nge_f16", "s.cmp.nge.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 89)]).writes(&[SCC]),
    op("s_cmp_nge_f32", "s.cmp.nge.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 73)]).writes(&[SCC]),
    op("s_cmp_ngt_f16", "s.cmp.ngt.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 91)]).writes(&[SCC]),
    op("s_cmp_ngt_f32", "s.cmp.ngt.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 75)]).writes(&[SCC]),
    op("s_cmp_nle_f16", "s.cmp.nle.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 92)]).writes(&[SCC]),
    op("s_cmp_nle_f32", "s.cmp.nle.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 76)]).writes(&[SCC]),
    op("s_cmp_nlg_f16", "s.cmp.nlg.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 90)]).writes(&[SCC]),
    op("s_cmp_nlg_f32", "s.cmp.nlg.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 74)]).writes(&[SCC]),
    op("s_cmp_nlt_f16", "s.cmp.nlt.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 94)]).writes(&[SCC]),
    op("s_cmp_nlt_f32", "s.cmp.nlt.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 78)]).writes(&[SCC]),
    op("s_cmp_o_f16", "s.cmp.o.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 87)]).writes(&[SCC]),
    op("s_cmp_o_f32", "s.cmp.o.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 71)]).writes(&[SCC]),
    op("s_cmp_u_f16", "s.cmp.u.f16", Salu, &[SccCompare], RF16SCK_RF16SCK, &[(&SOPC_2, 88)]).writes(&[SCC]),
    op("s_cmp_u_f32", "s.cmp.u.f32", Salu, &[SccCompare], RF32SCK_RF32SCK, &[(&SOPC_2, 72)]).writes(&[SCC]),
    op("s_code_end", "s.code.end", Salu, &[Foreign], &[], &[(&SOPP_0, 31)]),
    op("s_cselect_b32", "s.cselect.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 48)]).calc(Pick, [At(1), At(2), Just(0)]).reads(&[SCC]),
    op("s_cselect_b64", "s.cselect.b64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 49)]).reads(&[SCC]),
    op("s_ctz_i32_b32", "s.ff1.i32.b32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 8)]),
    op("s_ctz_i32_b64", "s.ff1.i32.b64", Salu, &[], WI32S_RI64SCK, &[(&SOP1_2, 9)]),
    op("s_cvt_f16_f32", "s.cvt.f16.f32", Salu, &[], WF16S_RF32SCK, &[(&SOP1_2, 104)]),
    op("s_cvt_f32_f16", "s.cvt.f32.f16", Salu, &[], WF32S_RF16SCK, &[(&SOP1_2, 105)]),
    op("s_cvt_f32_i32", "s.cvt.f32.i32", Salu, &[], WF32S_RI32SCK, &[(&SOP1_2, 100)]),
    op("s_cvt_f32_u32", "s.cvt.f32.u32", Salu, &[], WF32S_RI32SCK, &[(&SOP1_2, 101)]),
    op("s_cvt_hi_f32_f16", "s.cvt.hi.f32.f16", Salu, &[], WF32S_RF16SCK, &[(&SOP1_2, 106)]),
    op("s_cvt_i32_f32", "s.cvt.i32.f32", Salu, &[], WI32S_RF32SCK, &[(&SOP1_2, 102)]),
    op("s_cvt_pk_rtz_f16_f32", "s.cvt.pk.rtz.f16.f32", Salu, &[], WF16S_RF32SCK_RF32SCK, &[(&SOP2_3, 72)]),
    op("s_cvt_u32_f32", "s.cvt.u32.f32", Salu, &[], WI32S_RF32SCK, &[(&SOP1_2, 103)]),
    op("s_dcache_inv", "s.dcache.inv", Smem, &[NoClause], &[], &[(&SMEM_0, 33)]).moves(4, KM),
    op("s_decperflevel", "s.decperflevel", Salu, &[], RI16I, &[(&SOPP_1, 57)]),
    op("s_delay_alu", "s.delay.alu", Salu, &[AnyClause], RI16I, &[(&SOPP_1, 7)]),
    op("s_denorm_mode", "s.denorm.mode", Salu, &[], RI16I, &[(&SOPP_1, 18)]),
    op("s_endpgm", "s.endpgm", Salu, &[Always, End], &[], &[(&SOPP_0, 48)]),
    op("s_endpgm_saved", "s.endpgm.saved", Salu, &[Always, End], &[], &[(&SOPP_0, 49)]),
    op("s_floor_f16", "s.floor.f16", Salu, &[], WF16S_RF16SCK, &[(&SOP1_2, 108)]),
    op("s_floor_f32", "s.floor.f32", Salu, &[], WF32S_RF32SCK, &[(&SOP1_2, 97)]),
    op("s_fmaak_f32", "s.fmaak.f32", Salu, &[], WF32S_RF32SCK_RF32SCK_RI32K, &[(&SOP2_LIT_4, 69)]),
    op("s_fmac_f16", "s.fmac.f16", Salu, &[], RWF16S_RF16SCK_RF16SCK, &[(&SOP2_3, 78)]),
    op("s_fmac_f32", "s.fmac.f32", Salu, &[], RWF32S_RF32SCK_RF32SCK, &[(&SOP2_3, 71)]),
    op("s_fmamk_f32", "s.fmamk.f32", Salu, &[], WF32S_RF32SCK_RI32K_RF32SCK, &[(&SOP2_LIT_4A, 70)]),
    op("s_getpc_b64", "s.getpc.b64", Salu, &[], WI64S, &[(&SOP1_1A, 71)]),
    op("s_getreg_b32", "s.getreg.b32", Salu, &[HwReg, PerWave], WI32S_RI16IH, &[(&SOPK_2, 17)]),
    op("s_icache_inv", "s.icache.inv", Salu, &[AnyClause], &[], &[(&SOPP_0, 60)]),
    op("s_incperflevel", "s.incperflevel", Salu, &[], RI16I, &[(&SOPP_1, 56)]),
    op("s_load_b128", "s.load.b128", Smem, &[Load, Unordered], WI128S_RI64S_RI32SI, &[(&SMEM_3B, 2), (&SMEM_3C, 2)]).moves(16, KM),
    op("s_load_b256", "s.load.b256", Smem, &[Load, Unordered], WI256S_RI64S_RI32SI, &[(&SMEM_3B, 3), (&SMEM_3C, 3)]).moves(32, KM),
    op("s_load_b32", "s.load.b32", Smem, &[Load, Unordered], WI32S_RI64S_RI32SI, &[(&SMEM_3B, 0), (&SMEM_3C, 0)]).moves(4, KM),
    op("s_load_b512", "s.load.b512", Smem, &[Load, Unordered], WI512S_RI64S_RI32SI, &[(&SMEM_3B, 4), (&SMEM_3C, 4)]).moves(64, KM),
    op("s_load_b64", "s.load.b64", Smem, &[Load, Unordered], WI64S_RI64S_RI32SI, &[(&SMEM_3B, 1), (&SMEM_3C, 1)]).moves(8, KM),
    op("s_load_b96", "s.load.b96", Smem, &[Load, Unordered], WI96S_RI64S_RI32SI, &[(&SMEM_3B, 5), (&SMEM_3C, 5)]).moves(12, KM),
    op("s_load_i16", "s.load.i16", Smem, &[Load, Unordered], WI32S_RI64S_RI32SI, &[(&SMEM_3B, 10), (&SMEM_3C, 10)]).moves(2, KM),
    op("s_load_i8", "s.load.i8", Smem, &[Load, Unordered], WI32S_RI64S_RI32SI, &[(&SMEM_3B, 8), (&SMEM_3C, 8)]).moves(1, KM),
    op("s_load_u16", "s.load.u16", Smem, &[Load, Unordered], WI32S_RI64S_RI32SI, &[(&SMEM_3B, 11), (&SMEM_3C, 11)]).moves(2, KM),
    op("s_load_u8", "s.load.u8", Smem, &[Load, Unordered], WI32S_RI64S_RI32SI, &[(&SMEM_3B, 9), (&SMEM_3C, 9)]).moves(1, KM),
    op("s_lshl1_add_u32", "s.lshl1.add.u32", Salu, &[SccCarry], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 14)]).calc(ShlAdd, [At(1), Just(1), At(2)]).writes(&[SCC]),
    op("s_lshl2_add_u32", "s.lshl2.add.u32", Salu, &[SccCarry], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 15)]).calc(ShlAdd, [At(1), Just(2), At(2)]).writes(&[SCC]),
    op("s_lshl3_add_u32", "s.lshl3.add.u32", Salu, &[SccCarry], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 16)]).calc(ShlAdd, [At(1), Just(3), At(2)]).writes(&[SCC]),
    op("s_lshl4_add_u32", "s.lshl4.add.u32", Salu, &[SccCarry], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 17)]).calc(ShlAdd, [At(1), Just(4), At(2)]).writes(&[SCC]),
    op("s_lshl_b32", "s.lshl.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 8)]).calc(ShlAdd, [At(1), At(2), Just(0)]).writes(&[SCC]),
    op("s_lshl_b64", "s.lshl.b64", Salu, &[], WI64S_RI64SCK_RI32SCK, &[(&SOP2_3, 9)]).writes(&[SCC]),
    op("s_lshr_b32", "s.lshr.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 10)]).calc(Shr, [At(1), At(2), Just(0)]).writes(&[SCC]),
    op("s_lshr_b64", "s.lshr.b64", Salu, &[], WI64S_RI64SCK_RI32SCK, &[(&SOP2_3, 11)]).writes(&[SCC]),
    op("s_max_i32", "s.max.i32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 20)]).writes(&[SCC]),
    op("s_max_num_f16", "s.max.f16", Salu, &[], WF16S_RF16SCK_RF16SCK, &[(&SOP2_3, 76)]),
    op("s_max_num_f32", "s.max.f32", Salu, &[], WF32S_RF32SCK_RF32SCK, &[(&SOP2_3, 67)]),
    op("s_max_u32", "s.max.u32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 21)]).calc(Max, [At(1), At(2), Just(0)]).writes(&[SCC]),
    op("s_maximum_f16", "s.maximum.f16", Salu, &[], WF16S_RF16SCK_RF16SCK, &[(&SOP2_3, 82)]),
    op("s_maximum_f32", "s.maximum.f32", Salu, &[], WF32S_RF32SCK_RF32SCK, &[(&SOP2_3, 80)]),
    op("s_min_i32", "s.min.i32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 18)]).writes(&[SCC]),
    op("s_min_num_f16", "s.min.f16", Salu, &[], WF16S_RF16SCK_RF16SCK, &[(&SOP2_3, 75)]),
    op("s_min_num_f32", "s.min.f32", Salu, &[], WF32S_RF32SCK_RF32SCK, &[(&SOP2_3, 66)]),
    op("s_min_u32", "s.min.u32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 19)]).calc(Min, [At(1), At(2), Just(0)]).writes(&[SCC]),
    op("s_minimum_f16", "s.minimum.f16", Salu, &[], WF16S_RF16SCK_RF16SCK, &[(&SOP2_3, 81)]),
    op("s_minimum_f32", "s.minimum.f32", Salu, &[], WF32S_RF32SCK_RF32SCK, &[(&SOP2_3, 79)]),
    op("s_mov_b32", "s.mov.b32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 0)]).calc(Copy, [At(1), Just(0), Just(0)]),
    op("s_mov_b64", "s.mov.b64", Salu, &[], WI64S_RI64SCK, &[(&SOP1_2, 1)]).calc(Masks, [Just(0), Just(0), Just(0)]),
    op("s_movk_i32", "s.movk.i32", Salu, &[], WI32S_RI16I, &[(&SOPK_2, 0)]),
    op("s_movreld_b32", "s.movreld.b32", Salu, &[Foreign], WI32S_RI32SCK, &[(&SOP1_2, 66)]).reads(&[M0]),
    op("s_movreld_b64", "s.movreld.b64", Salu, &[Foreign], WI64S_RI64SCK, &[(&SOP1_2, 67)]).reads(&[M0]),
    op("s_movrels_b32", "s.movrels.b32", Salu, &[Foreign], WI32S_RI32S, &[(&SOP1_2, 64)]).reads(&[M0]),
    op("s_movrels_b64", "s.movrels.b64", Salu, &[Foreign], WI64S_RI64S, &[(&SOP1_2, 65)]).reads(&[M0]),
    op("s_movrelsd_2_b32", "s.movrelsd.2.b32", Salu, &[Foreign], WI32S_RI32S, &[(&SOP1_2, 68)]).reads(&[M0]),
    op("s_mul_f16", "s.mul.f16", Salu, &[], WF16S_RF16SCK_RF16SCK, &[(&SOP2_3, 77)]),
    op("s_mul_f32", "s.mul.f32", Salu, &[], WF32S_RF32SCK_RF32SCK, &[(&SOP2_3, 68)]),
    op("s_mul_hi_i32", "s.mul.hi.i32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 46)]),
    op("s_mul_hi_u32", "s.mul.hi.u32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 45)]),
    op("s_mul_i32", "s.mul.i32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 44)]).calc(Mul, [At(1), At(2), Just(0)]),
    op("s_mul_u64", "s.mul.u64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 85)]),
    op("s_mulk_i32", "s.mulk.i32", Salu, &[], RWI32S_RI16I, &[(&SOPK_2, 16)]),
    op("s_nand_b32", "s.nand.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 28)]).writes(&[SCC]),
    op("s_nand_b64", "s.nand.b64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 29)]).writes(&[SCC]),
    op("s_nand_saveexec_b32", "s.nand.saveexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 38)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_nand_saveexec_b64", "s.nand.saveexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 39)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_nop", "s.nop", Salu, &[Nop, AnyClause], RI16I, &[(&SOPP_1, 0)]),
    op("s_nor_b32", "s.nor.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 30)]).writes(&[SCC]),
    op("s_nor_b64", "s.nor.b64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 31)]).writes(&[SCC]),
    op("s_nor_saveexec_b32", "s.nor.saveexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 40)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_nor_saveexec_b64", "s.nor.saveexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 41)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_not_b32", "s.not.b32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 30)]).writes(&[SCC]),
    op("s_not_b64", "s.not.b64", Salu, &[], WI64S_RI64SCK, &[(&SOP1_2, 31)]).writes(&[SCC]),
    op("s_or_b32", "s.or.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 24)]).calc(Or, [At(1), At(2), Just(0)]).writes(&[SCC]),
    op("s_or_b64", "s.or.b64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 25)]).writes(&[SCC]),
    op("s_or_not0_saveexec_b32", "s.or.not0.saveexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 46)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_or_not0_saveexec_b64", "s.or.not0.saveexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 47)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_or_not1_b32", "s.orn2.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 36)]).writes(&[SCC]),
    op("s_or_not1_b64", "s.orn2.b64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 37)]).writes(&[SCC]),
    op("s_or_not1_saveexec_b32", "s.orn2.saveexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 50)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_or_not1_saveexec_b64", "s.orn2.saveexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 51)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_or_saveexec_b32", "s.or.saveexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 34)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_or_saveexec_b64", "s.or.saveexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 35)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_pack_hh_b32_b16", "s.pack.hh.b32.b16", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 52)]),
    op("s_pack_hl_b32_b16", "s.pack.hl.b32.b16", Salu, &[], WI32S_RI32SCK_RI16SCK, &[(&SOP2_3, 53)]),
    op("s_pack_lh_b32_b16", "s.pack.lh.b32.b16", Salu, &[], WI32S_RI16SCK_RI32SCK, &[(&SOP2_3, 51)]),
    op("s_pack_ll_b32_b16", "s.pack.ll.b32.b16", Salu, &[], WI32S_RI16SCK_RI16SCK, &[(&SOP2_3, 50)]),
    op("s_prefetch_data", "s.prefetch.data", Smem, &[], RI64S_RI32I_RI32SZ_RI32I, &[(&SMEM_4, 38)]).moves(4, KM),
    op("s_prefetch_data_pc_rel", "s.prefetch.data.pc.rel", Smem, &[], RI32I_RI32SZ_RI32I, &[(&SMEM_3D, 40)]).moves(4, KM),
    op("s_prefetch_inst", "s.prefetch.inst", Smem, &[], RI64S_RI32I_RI32SZ_RI32I, &[(&SMEM_4, 36)]).moves(4, KM),
    op("s_prefetch_inst_pc_rel", "s.prefetch.inst.pc.rel", Smem, &[], RI32I_RI32SZ_RI32I, &[(&SMEM_3D, 37)]).moves(4, KM),
    op("s_quadmask_b32", "s.quadmask.b32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 26)]).writes(&[SCC]),
    op("s_quadmask_b64", "s.quadmask.b64", Salu, &[], WI64S_RI64SCK, &[(&SOP1_2, 27)]).writes(&[SCC]),
    op("s_rfe_b64", "s.rfe.b64", Salu, &[Foreign], RI64S, &[(&SOP1_1, 74)]),
    op("s_rndne_f16", "s.rndne.f16", Salu, &[], WF16S_RF16SCK, &[(&SOP1_2, 110)]),
    op("s_rndne_f32", "s.rndne.f32", Salu, &[], WF32S_RF32SCK, &[(&SOP1_2, 99)]),
    op("s_round_mode", "s.round.mode", Salu, &[], RI16I, &[(&SOPP_1, 17)]),
    op("s_sendmsg", "s.sendmsg", Salu, &[], RI16I, &[(&SOPP_1, 54)]).reads(&[M0]),
    op("s_sendmsg_rtn_b32", "s.sendmsg.rtn.b32", Salu, &[Unordered, PerWave], WI32S_RI32I, &[(&SOP1_2A, 76)]).moves(0, KM),
    op("s_sendmsg_rtn_b64", "s.sendmsg.rtn.b64", Salu, &[Unordered, PerWave], WI64S_RI32I, &[(&SOP1_2A, 77)]).moves(0, KM),
    op("s_sendmsghalt", "s.sendmsghalt", Salu, &[], RI16I, &[(&SOPP_1, 55)]).reads(&[M0]),
    op("s_sethalt", "s.sethalt", Salu, &[], RI16I, &[(&SOPP_1, 2)]),
    op("s_setkill", "s.setkill", Salu, &[], RI16I, &[(&SOPP_1, 1)]),
    op("s_setpc_b64", "s.setpc.b64", Salu, &[Foreign, Branch, Always], RI64S, &[(&SOP1_1, 72)]),
    op("s_setprio", "s.setprio", Salu, &[AnyClause], RI16I, &[(&SOPP_1, 53)]),
    op("s_setreg_b32", "s.setreg.b32", Salu, &[HwReg], WI16IH_RI32S, &[(&SOPK_2B, 18)]),
    op("s_setreg_imm32_b32", "s.setreg.imm32.b32", Salu, &[HwReg], WI16IH_RI32K, &[(&SOPK_LIT_2, 19)]),
    op("s_sext_i32_i16", "s.sext.i32.i16", Salu, &[], WI32S_RI16SCK, &[(&SOP1_2, 15)]),
    op("s_sext_i32_i8", "s.sext.i32.i8", Salu, &[], WI32S_RI16SCK, &[(&SOP1_2, 14)]),
    op("s_sleep", "s.sleep", Salu, &[], RI16I, &[(&SOPP_1, 3)]),
    op("s_sleep_var", "s.sleep.var", Salu, &[], RI32SCK, &[(&SOP1_1, 88)]),
    op("s_sub_co_ci_u32", "s.subb.u32", Salu, &[SccCarry, SccCarryIn], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 5)]).reads(&[SCC]).writes(&[SCC]),
    op("s_sub_co_i32", "s.sub.co.i32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 3)]).writes(&[SCC]),
    op("s_sub_co_u32", "s.sub.u32", Salu, &[SccCarry], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 1)]).calc(Sub, [At(1), At(2), Just(0)]).writes(&[SCC]),
    op("s_sub_f16", "s.sub.f16", Salu, &[], WF16S_RF16SCK_RF16SCK, &[(&SOP2_3, 74)]),
    op("s_sub_f32", "s.sub.f32", Salu, &[], WF32S_RF32SCK_RF32SCK, &[(&SOP2_3, 65)]),
    op("s_sub_nc_u64", "s.sub.nc.u64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 84)]),
    op("s_swappc_b64", "s.swappc.b64", Salu, &[Foreign], WI64S_RI64S, &[(&SOP1_2, 73)]),
    op("s_trap", "s.trap", Salu, &[], RI16I, &[(&SOPP_1, 16)]),
    op("s_trunc_f16", "s.trunc.f16", Salu, &[], WF16S_RF16SCK, &[(&SOP1_2, 109)]),
    op("s_trunc_f32", "s.trunc.f32", Salu, &[], WF32S_RF32SCK, &[(&SOP1_2, 98)]),
    op("s_ttracedata", "s.ttracedata", Salu, &[], &[], &[(&SOPP_0, 58)]).reads(&[M0]),
    op("s_ttracedata_imm", "s.ttracedata.imm", Salu, &[], RI16I, &[(&SOPP_1, 59)]).reads(&[M0]),
    op("s_version", "s.version", Salu, &[AnyClause], RI16I, &[(&SOPK_1, 1)]),
    op("s_wait_alu", "s.wait.alu", Salu, &[AnyClause], &[], &[(&SOPP_0A, 8)]),
    op("s_wait_alu", "s.wait.alu", Salu, &[AnyClause], RI16I, &[(&SOPP_1, 8)]),
    op("s_wait_bvhcnt", "s.wait.bvhcnt", Salu, &[Wait, AnyClause], RI16I, &[(&SOPP_1, 67)]),
    op("s_wait_dscnt", "s.wait.dscnt", Salu, &[Wait, AnyClause], RI16I, &[(&SOPP_1, 70)]),
    op("s_wait_event", "s.wait.event", Salu, &[AnyClause], RI16I, &[(&SOPP_1, 11)]),
    op("s_wait_expcnt", "s.wait.expcnt", Salu, &[Wait, AnyClause], RI16I, &[(&SOPP_1, 68)]),
    op("s_wait_idle", "s.wait.idle", Salu, &[Wait, AnyClause], &[], &[(&SOPP_0, 10)]),
    op("s_wait_kmcnt", "s.wait.kmcnt", Salu, &[Wait, AnyClause], RI16I, &[(&SOPP_1, 71)]),
    op("s_wait_loadcnt", "s.wait.loadcnt", Salu, &[Wait, AnyClause], RI16I, &[(&SOPP_1, 64)]),
    op("s_wait_loadcnt_dscnt", "s.wait.loadcnt.dscnt", Salu, &[Wait, AnyClause], RI16I, &[(&SOPP_1, 72)]),
    op("s_wait_samplecnt", "s.wait.samplecnt", Salu, &[Wait, AnyClause], RI16I, &[(&SOPP_1, 66)]),
    op("s_wait_storecnt", "s.wait.storecnt", Salu, &[Wait, AnyClause], RI16I, &[(&SOPP_1, 65)]),
    op("s_wait_storecnt_dscnt", "s.wait.storecnt.dscnt", Salu, &[Wait, AnyClause], RI16I, &[(&SOPP_1, 73)]),
    op("s_waitcnt", "s.waitcnt", Salu, &[Foreign], &[], &[(&SOPP_0B, 9)]),
    op("s_wakeup", "s.wakeup", Salu, &[], &[], &[(&SOPP_0, 52)]),
    op("s_wqm_b32", "s.wqm.b32", Salu, &[], WI32S_RI32SCK, &[(&SOP1_2, 28)]).writes(&[SCC]),
    op("s_wqm_b64", "s.wqm.b64", Salu, &[], WI64S_RI64SCK, &[(&SOP1_2, 29)]).writes(&[SCC]),
    op("s_xnor_b32", "s.xnor.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 32)]).writes(&[SCC]),
    op("s_xnor_b64", "s.xnor.b64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 33)]).writes(&[SCC]),
    op("s_xnor_saveexec_b32", "s.xnor.saveexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 42)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_xnor_saveexec_b64", "s.xnor.saveexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 43)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_xor_b32", "s.xor.b32", Salu, &[], WI32S_RI32SCK_RI32SCK, &[(&SOP2_3, 26)]).calc(Xor, [At(1), At(2), Just(0)]).writes(&[SCC]),
    op("s_xor_b64", "s.xor.b64", Salu, &[], WI64S_RI64SCK_RI64SCK, &[(&SOP2_3, 27)]).writes(&[SCC]),
    op("s_xor_saveexec_b32", "s.xor.saveexec.b32", Salu, &[WritesExec], WI32S_RI32SCK, &[(&SOP1_2, 36)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("s_xor_saveexec_b64", "s.xor.saveexec.b64", Salu, &[WritesExec], WI64S_RI64SCK, &[(&SOP1_2, 37)]).reads(&[EXEC]).writes(&[EXEC, SCC]),
    op("scratch_load_b128", "scratch.load.b128", Vmem, &[Load, Flat], WI128V_RI32VO_RI32SO, &[(&VSCRATCH_3, 23)]).moves(16, LOAD).reads(&[EXEC]),
    op("scratch_load_b32", "scratch.load.b32", Vmem, &[Load, Flat], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 20)]).moves(4, LOAD).reads(&[EXEC]),
    op("scratch_load_b64", "scratch.load.b64", Vmem, &[Load, Flat], WI64V_RI32VO_RI32SO, &[(&VSCRATCH_3, 21)]).moves(8, LOAD).reads(&[EXEC]),
    op("scratch_load_b96", "scratch.load.b96", Vmem, &[Load, Flat], WI96V_RI32VO_RI32SO, &[(&VSCRATCH_3, 22)]).moves(12, LOAD).reads(&[EXEC]),
    op("scratch_load_block", "scratch.load.block", Vmem, &[Load, Flat], WI1024V_RI32VO_RI32SO, &[(&VSCRATCH_3, 83)]).moves(4, LOAD).reads(&[EXEC]),
    op("scratch_load_d16_b16", "scratch.load.d16.b16", Vmem, &[Load, Flat, Partial], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 32)]).moves(2, LOAD).reads(&[EXEC]),
    op("scratch_load_d16_hi_b16", "scratch.load.d16.hi.b16", Vmem, &[Load, Flat, Partial], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 35)]).moves(2, LOAD).reads(&[EXEC]),
    op("scratch_load_d16_hi_i8", "scratch.load.d16.hi.i8", Vmem, &[Load, Flat, Partial], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 34)]).moves(1, LOAD).reads(&[EXEC]),
    op("scratch_load_d16_hi_u8", "scratch.load.d16.hi.u8", Vmem, &[Load, Flat, Partial], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 33)]).moves(1, LOAD).reads(&[EXEC]),
    op("scratch_load_d16_i8", "scratch.load.d16.i8", Vmem, &[Load, Flat, Partial], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 31)]).moves(1, LOAD).reads(&[EXEC]),
    op("scratch_load_d16_u8", "scratch.load.d16.u8", Vmem, &[Load, Flat, Partial], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 30)]).moves(1, LOAD).reads(&[EXEC]),
    op("scratch_load_i16", "scratch.load.i16", Vmem, &[Load, Flat], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 19)]).moves(2, LOAD).reads(&[EXEC]),
    op("scratch_load_i8", "scratch.load.i8", Vmem, &[Load, Flat], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 17)]).moves(1, LOAD).reads(&[EXEC]),
    op("scratch_load_u16", "scratch.load.u16", Vmem, &[Load, Flat], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 18)]).moves(2, LOAD).reads(&[EXEC]),
    op("scratch_load_u8", "scratch.load.u8", Vmem, &[Load, Flat], WI32V_RI32VO_RI32SO, &[(&VSCRATCH_3, 16)]).moves(1, LOAD).reads(&[EXEC]),
    op("scratch_store_b128", "scratch.store.b128", Vmem, &[Store, Flat], RI32VO_RI128V_RI32SO, &[(&VSCRATCH_3A, 29)]).moves(16, STORE).reads(&[EXEC]),
    op("scratch_store_b16", "scratch.store.b16", Vmem, &[Store, Flat], RI32VO_RI32V_RI32SO, &[(&VSCRATCH_3A, 25)]).moves(2, STORE).reads(&[EXEC]),
    op("scratch_store_b32", "scratch.store.b32", Vmem, &[Store, Flat], RI32VO_RI32V_RI32SO, &[(&VSCRATCH_3A, 26)]).moves(4, STORE).reads(&[EXEC]),
    op("scratch_store_b64", "scratch.store.b64", Vmem, &[Store, Flat], RI32VO_RI64V_RI32SO, &[(&VSCRATCH_3A, 27)]).moves(8, STORE).reads(&[EXEC]),
    op("scratch_store_b8", "scratch.store.b8", Vmem, &[Store, Flat], RI32VO_RI32V_RI32SO, &[(&VSCRATCH_3A, 24)]).moves(1, STORE).reads(&[EXEC]),
    op("scratch_store_b96", "scratch.store.b96", Vmem, &[Store, Flat], RI32VO_RI96V_RI32SO, &[(&VSCRATCH_3A, 28)]).moves(12, STORE).reads(&[EXEC]),
    op("scratch_store_block", "scratch.store.block", Vmem, &[Store, Flat], RI32VO_RI1024V_RI32SO, &[(&VSCRATCH_3A, 84)]).moves(4, STORE).reads(&[EXEC]),
    op("scratch_store_d16_hi_b16", "scratch.store.d16.hi.b16", Vmem, &[Store, Flat, Partial], RI32VO_RI32V_RI32SO, &[(&VSCRATCH_3A, 37)]).moves(2, STORE).reads(&[EXEC]),
    op("scratch_store_d16_hi_b8", "scratch.store.d16.hi.b8", Vmem, &[Store, Flat, Partial], RI32VO_RI32V_RI32SO, &[(&VSCRATCH_3A, 36)]).moves(1, STORE).reads(&[EXEC]),
    op("tbuffer_load_d16_format_x", "tbuffer.load.d16.format.x", Vmem, &[Foreign, Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 136)]).moves(4, LOAD).reads(&[EXEC]),
    op("tbuffer_load_d16_format_xy", "tbuffer.load.d16.format.xy", Vmem, &[Foreign, Load, Partial], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 137)]).moves(4, LOAD).reads(&[EXEC]),
    op("tbuffer_load_d16_format_xyz", "tbuffer.load.d16.format.xyz", Vmem, &[Foreign, Load, Partial], WI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 138)]).moves(4, LOAD).reads(&[EXEC]),
    op("tbuffer_load_d16_format_xyzw", "tbuffer.load.d16.format.xyzw", Vmem, &[Foreign, Load, Partial], WI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 139)]).moves(4, LOAD).reads(&[EXEC]),
    op("tbuffer_load_format_x", "tbuffer.load.format.x", Vmem, &[Foreign, Load], WI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 128)]).moves(4, LOAD).reads(&[EXEC]),
    op("tbuffer_load_format_xy", "tbuffer.load.format.xy", Vmem, &[Foreign, Load], WI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 129)]).moves(4, LOAD).reads(&[EXEC]),
    op("tbuffer_load_format_xyz", "tbuffer.load.format.xyz", Vmem, &[Foreign, Load], WI96V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 130)]).moves(4, LOAD).reads(&[EXEC]),
    op("tbuffer_load_format_xyzw", "tbuffer.load.format.xyzw", Vmem, &[Foreign, Load], WI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4B, 131)]).moves(4, LOAD).reads(&[EXEC]),
    op("tbuffer_store_d16_format_x", "tbuffer.store.d16.format.x", Vmem, &[Foreign, Store, Partial], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 140)]).moves(4, STORE).reads(&[EXEC]),
    op("tbuffer_store_d16_format_xy", "tbuffer.store.d16.format.xy", Vmem, &[Foreign, Store, Partial], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 141)]).moves(4, STORE).reads(&[EXEC]),
    op("tbuffer_store_d16_format_xyz", "tbuffer.store.d16.format.xyz", Vmem, &[Foreign, Store, Partial], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 142)]).moves(4, STORE).reads(&[EXEC]),
    op("tbuffer_store_d16_format_xyzw", "tbuffer.store.d16.format.xyzw", Vmem, &[Foreign, Store, Partial], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 143)]).moves(4, STORE).reads(&[EXEC]),
    op("tbuffer_store_format_x", "tbuffer.store.format.x", Vmem, &[Foreign, Store], RI32V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 132)]).moves(4, STORE).reads(&[EXEC]),
    op("tbuffer_store_format_xy", "tbuffer.store.format.xy", Vmem, &[Foreign, Store], RI64V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 133)]).moves(4, STORE).reads(&[EXEC]),
    op("tbuffer_store_format_xyz", "tbuffer.store.format.xyz", Vmem, &[Foreign, Store], RI96V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 134)]).moves(4, STORE).reads(&[EXEC]),
    op("tbuffer_store_format_xyzw", "tbuffer.store.format.xyzw", Vmem, &[Foreign, Store], RI128V_RI64VOIDXENOFFEN_RI128S_RI32SZ, &[(&VBUFFER_4C, 135)]).moves(4, STORE).reads(&[EXEC]),
    op("v_add3_u32", "v.add3.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 597)]).calc(Add, [At(1), At(2), At(3)]).reads(&[EXEC]),
    op("v_add3_u32_e64_dpp", "v.add3.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 597), (&VOP3_DPP8_4A, 597), (&VOP3_DPP16_4, 597)]).of("v_add3_u32").reads(&[EXEC]),
    op("v_add_co_ci_u32", "v.addc.co.u32", Valu, &[MaskOfM0], WI32V_WI32S_RI32VSCK_RI32VSCK_RI32S, &[(&VOP2_5, 32), (&VOP3SD_5, 288)]).reads(&[EXEC]),
    op("v_add_co_ci_u32_dpp", "v.addc.co.u32.dpp", Valu, &[CrossLane, Partial, Dpp, MaskOfM0], WI32V_WI32S_RI32V_RI32V_RI32S, &[(&VOP2_DPP8_5, 32), (&VOP2_DPP8_5A, 32), (&VOP2_DPP16_5, 32)]).of("v_add_co_ci_u32").reads(&[EXEC]),
    op("v_add_co_ci_u32_e32", "v.addc.co.u32", Valu, &[MaskOfM0], WI32V_WI32S_RI32VSCK_RI32VSCK_RI32S, &[(&VOP2_5, 32)]).of("v_add_co_ci_u32").reads(&[EXEC]),
    op("v_add_co_ci_u32_e64", "v.addc.co.u32", Valu, &[MaskOfM0], WI32V_WI32S_RI32VSCK_RI32VSCK_RI32S, &[(&VOP3SD_5, 288)]).of("v_add_co_ci_u32").reads(&[EXEC]),
    op("v_add_co_ci_u32_e64_dpp", "v.addc.co.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp, MaskOfM0], WI32V_WI32S_RI32V_RI32VSC_RI32S, &[(&VOP3SD_DPP8_5, 288), (&VOP3SD_DPP8_5A, 288), (&VOP3SD_DPP16_5, 288)]).of("v_add_co_ci_u32").reads(&[EXEC]),
    op("v_add_co_u32", "v.add.co.u32", Valu, &[], WI32V_WI32S_RI32VSCK_RI32VSCK, &[(&VOP3SD_4, 768)]).reads(&[EXEC]),
    op("v_add_co_u32_e64_dpp", "v.add.co.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_WI32S_RI32V_RI32VSC, &[(&VOP3SD_DPP8_4, 768), (&VOP3SD_DPP8_4A, 768), (&VOP3SD_DPP16_4, 768)]).of("v_add_co_u32").reads(&[EXEC]),
    op("v_add_f16", "v.add.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 50), (&VOP3_3, 306)]).reads(&[EXEC]),
    op("v_add_f16_dpp", "v.add.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VNM, &[(&VOP2_DPP8_3, 50), (&VOP2_DPP8_3A, 50), (&VOP2_DPP16_3, 50)]).of("v_add_f16").reads(&[EXEC]),
    op("v_add_f16_e32", "v.add.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 50)]).of("v_add_f16").reads(&[EXEC]),
    op("v_add_f16_e64", "v.add.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3, 306)]).of("v_add_f16").reads(&[EXEC]),
    op("v_add_f16_e64_dpp", "v.add.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3L, 306), (&VOP3_DPP8_3M, 306), (&VOP3_DPP16_3F, 306)]).of("v_add_f16").reads(&[EXEC]),
    op("v_add_f32", "v.add.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 3), (&VOP3_3A, 259)]).reads(&[EXEC]),
    op("v_add_f32_dpp", "v.add.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VNM, &[(&VOP2_DPP8_3, 3), (&VOP2_DPP8_3A, 3), (&VOP2_DPP16_3, 3)]).of("v_add_f32").reads(&[EXEC]),
    op("v_add_f32_e32", "v.add.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 3)]).of("v_add_f32").reads(&[EXEC]),
    op("v_add_f32_e64", "v.add.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3A, 259)]).of("v_add_f32").reads(&[EXEC]),
    op("v_add_f32_e64_dpp", "v.add.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3N, 259), (&VOP3_DPP8_3O, 259), (&VOP3_DPP16_3G, 259)]).of("v_add_f32").reads(&[EXEC]),
    op("v_add_f64", "v.add.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP2_3, 2), (&VOP3_3A, 258)]).reads(&[EXEC]),
    op("v_add_f64_e32", "v.add.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP2_3, 2)]).of("v_add_f64").reads(&[EXEC]),
    op("v_add_f64_e64", "v.add.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_3A, 258)]).of("v_add_f64").reads(&[EXEC]),
    op("v_add_lshl_u32", "v.add.lshl.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 583)]).calc(AddShl, [At(1), At(2), At(3)]).reads(&[EXEC]),
    op("v_add_lshl_u32_e64_dpp", "v.add.lshl.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 583), (&VOP3_DPP8_4A, 583), (&VOP3_DPP16_4, 583)]).of("v_add_lshl_u32").reads(&[EXEC]),
    op("v_add_nc_i16", "v.add.i16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3B, 781)]).reads(&[EXEC]),
    op("v_add_nc_i16_e64_dpp", "v.add.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 781), (&VOP3_DPP8_3A, 781), (&VOP3_DPP16_3, 781)]).of("v_add_nc_i16").reads(&[EXEC]),
    op("v_add_nc_i32", "v.add.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3C, 806)]).calc(Add, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_add_nc_i32_e64_dpp", "v.add.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 806), (&VOP3_DPP8_3C, 806), (&VOP3_DPP16_3A, 806)]).of("v_add_nc_i32").reads(&[EXEC]),
    op("v_add_nc_u16", "v.add.u16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3B, 771)]).reads(&[EXEC]),
    op("v_add_nc_u16_e64_dpp", "v.add.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 771), (&VOP3_DPP8_3A, 771), (&VOP3_DPP16_3, 771)]).of("v_add_nc_u16").reads(&[EXEC]),
    op("v_add_nc_u32", "v.add.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 37), (&VOP3_3C, 293)]).calc(Add, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_add_nc_u32_dpp", "v.add.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 37), (&VOP2_DPP8_3A, 37), (&VOP2_DPP16_3A, 37)]).of("v_add_nc_u32").reads(&[EXEC]),
    op("v_add_nc_u32_e32", "v.add.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 37)]).of("v_add_nc_u32").calc(Add, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_add_nc_u32_e64", "v.add.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3C, 293)]).of("v_add_nc_u32").calc(Add, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_add_nc_u32_e64_dpp", "v.add.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 293), (&VOP3_DPP8_3C, 293), (&VOP3_DPP16_3A, 293)]).of("v_add_nc_u32").reads(&[EXEC]),
    op("v_alignbit_b32", "v.alignbit.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI16VSCK, &[(&VOP3_4A, 534)]).reads(&[EXEC]),
    op("v_alignbit_b32_e64_dpp", "v.alignbit.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI16VSC, &[(&VOP3_DPP8_4B, 534), (&VOP3_DPP8_4C, 534), (&VOP3_DPP16_4A, 534)]).of("v_alignbit_b32").reads(&[EXEC]),
    op("v_alignbyte_b32", "v.alignbyte.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI16VSCK, &[(&VOP3_4A, 535)]).reads(&[EXEC]),
    op("v_alignbyte_b32_e64_dpp", "v.alignbyte.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI16VSC, &[(&VOP3_DPP8_4B, 535), (&VOP3_DPP8_4C, 535), (&VOP3_DPP16_4A, 535)]).of("v_alignbyte_b32").reads(&[EXEC]),
    op("v_and_b16", "v.and.b16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 866)]).reads(&[EXEC]),
    op("v_and_b16_e64_dpp", "v.and.b16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 866), (&VOP3_DPP8_3A, 866), (&VOP3_DPP16_3, 866)]).of("v_and_b16").reads(&[EXEC]),
    op("v_and_b32", "v.and.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 27), (&VOP3_3E, 283)]).calc(AndOr, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_and_b32_dpp", "v.and.b32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 27), (&VOP2_DPP8_3A, 27), (&VOP2_DPP16_3A, 27)]).of("v_and_b32").reads(&[EXEC]),
    op("v_and_b32_e32", "v.and.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 27)]).of("v_and_b32").calc(AndOr, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_and_b32_e64", "v.and.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 283)]).of("v_and_b32").calc(AndOr, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_and_b32_e64_dpp", "v.and.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 283), (&VOP3_DPP8_3C, 283), (&VOP3_DPP16_3A, 283)]).of("v_and_b32").reads(&[EXEC]),
    op("v_and_or_b32", "v.and.or.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 599)]).calc(AndOr, [At(1), At(2), At(3)]).reads(&[EXEC]),
    op("v_and_or_b32_e64_dpp", "v.and.or.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 599), (&VOP3_DPP8_4A, 599), (&VOP3_DPP16_4, 599)]).of("v_and_or_b32").reads(&[EXEC]),
    op("v_ashrrev_i16", "v.ashrrev.i16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 826)]).reads(&[EXEC]),
    op("v_ashrrev_i16_e64_dpp", "v.ashrrev.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 826), (&VOP3_DPP8_3A, 826), (&VOP3_DPP16_3, 826)]).of("v_ashrrev_i16").reads(&[EXEC]),
    op("v_ashrrev_i32", "v.ashrrev.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 26), (&VOP3_3E, 282)]).reads(&[EXEC]),
    op("v_ashrrev_i32_dpp", "v.ashrrev.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 26), (&VOP2_DPP8_3A, 26), (&VOP2_DPP16_3A, 26)]).of("v_ashrrev_i32").reads(&[EXEC]),
    op("v_ashrrev_i32_e32", "v.ashrrev.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 26)]).of("v_ashrrev_i32").reads(&[EXEC]),
    op("v_ashrrev_i32_e64", "v.ashrrev.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 282)]).of("v_ashrrev_i32").reads(&[EXEC]),
    op("v_ashrrev_i32_e64_dpp", "v.ashrrev.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 282), (&VOP3_DPP8_3C, 282), (&VOP3_DPP16_3A, 282)]).of("v_ashrrev_i32").reads(&[EXEC]),
    op("v_ashrrev_i64", "v.ashrrev.i64", Valu, &[], WS64V_RI32VSCK_RS64VSCK, &[(&VOP3_3F, 830)]).reads(&[EXEC]),
    op("v_bcnt_u32_b32", "v.bcnt.u32.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 798)]).reads(&[EXEC]),
    op("v_bcnt_u32_b32_e64_dpp", "v.bcnt.u32.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 798), (&VOP3_DPP8_3C, 798), (&VOP3_DPP16_3A, 798)]).of("v_bcnt_u32_b32").reads(&[EXEC]),
    op("v_bfe_i32", "v.bfe.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 529)]).reads(&[EXEC]),
    op("v_bfe_i32_e64_dpp", "v.bfe.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 529), (&VOP3_DPP8_4A, 529), (&VOP3_DPP16_4, 529)]).of("v_bfe_i32").reads(&[EXEC]),
    op("v_bfe_u32", "v.bfe.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 528)]).calc(Bits, [At(1), At(2), At(3)]).reads(&[EXEC]),
    op("v_bfe_u32_e64_dpp", "v.bfe.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 528), (&VOP3_DPP8_4A, 528), (&VOP3_DPP16_4, 528)]).of("v_bfe_u32").reads(&[EXEC]),
    op("v_bfi_b32", "v.bfi.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 530)]).reads(&[EXEC]),
    op("v_bfi_b32_e64_dpp", "v.bfi.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 530), (&VOP3_DPP8_4A, 530), (&VOP3_DPP16_4, 530)]).of("v_bfi_b32").reads(&[EXEC]),
    op("v_bfm_b32", "v.bfm.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 797)]).reads(&[EXEC]),
    op("v_bfm_b32_e64_dpp", "v.bfm.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 797), (&VOP3_DPP8_3C, 797), (&VOP3_DPP16_3A, 797)]).of("v_bfm_b32").reads(&[EXEC]),
    op("v_bfrev_b32", "v.bfrev.b32", Valu, &[], WI32V_RI32VSCK, &[(&VOP1_2, 56), (&VOP3_2, 440)]).reads(&[EXEC]),
    op("v_bfrev_b32_dpp", "v.bfrev.b32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP1_DPP8_2, 56), (&VOP1_DPP8_2A, 56), (&VOP1_DPP16_2, 56)]).of("v_bfrev_b32").reads(&[EXEC]),
    op("v_bfrev_b32_e32", "v.bfrev.b32", Valu, &[], WI32V_RI32VSCK, &[(&VOP1_2, 56)]).of("v_bfrev_b32").reads(&[EXEC]),
    op("v_bfrev_b32_e64", "v.bfrev.b32", Valu, &[], WI32V_RI32VSCK, &[(&VOP3_2, 440)]).of("v_bfrev_b32").reads(&[EXEC]),
    op("v_bfrev_b32_e64_dpp", "v.bfrev.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP3_DPP8_2, 440), (&VOP3_DPP8_2A, 440), (&VOP3_DPP16_2, 440)]).of("v_bfrev_b32").reads(&[EXEC]),
    op("v_ceil_f16", "v.ceil.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 92), (&VOP3_2A, 476)]).reads(&[EXEC]),
    op("v_ceil_f16_dpp", "v.ceil.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 92), (&VOP1_DPP8_2A, 92), (&VOP1_DPP16_2A, 92)]).of("v_ceil_f16").reads(&[EXEC]),
    op("v_ceil_f16_e32", "v.ceil.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 92)]).of("v_ceil_f16").reads(&[EXEC]),
    op("v_ceil_f16_e64", "v.ceil.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 476)]).of("v_ceil_f16").reads(&[EXEC]),
    op("v_ceil_f16_e64_dpp", "v.ceil.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 476), (&VOP3_DPP8_2C, 476), (&VOP3_DPP16_2A, 476)]).of("v_ceil_f16").reads(&[EXEC]),
    op("v_ceil_f32", "v.ceil.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 34), (&VOP3_2B, 418)]).reads(&[EXEC]),
    op("v_ceil_f32_dpp", "v.ceil.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 34), (&VOP1_DPP8_2A, 34), (&VOP1_DPP16_2A, 34)]).of("v_ceil_f32").reads(&[EXEC]),
    op("v_ceil_f32_e32", "v.ceil.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 34)]).of("v_ceil_f32").reads(&[EXEC]),
    op("v_ceil_f32_e64", "v.ceil.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP3_2B, 418)]).of("v_ceil_f32").reads(&[EXEC]),
    op("v_ceil_f32_e64_dpp", "v.ceil.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 418), (&VOP3_DPP8_2E, 418), (&VOP3_DPP16_2B, 418)]).of("v_ceil_f32").reads(&[EXEC]),
    op("v_ceil_f64", "v.ceil.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 24), (&VOP3_2B, 408)]).reads(&[EXEC]),
    op("v_ceil_f64_e32", "v.ceil.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 24)]).of("v_ceil_f64").reads(&[EXEC]),
    op("v_ceil_f64_e64", "v.ceil.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP3_2B, 408)]).of("v_ceil_f64").reads(&[EXEC]),
    op("v_cls_i32", "v.cls.i32", Valu, &[], WI32V_RI32VSCK, &[(&VOP1_2, 59), (&VOP3_2, 443)]).reads(&[EXEC]),
    op("v_cls_i32_dpp", "v.cls.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP1_DPP8_2, 59), (&VOP1_DPP8_2A, 59), (&VOP1_DPP16_2, 59)]).of("v_cls_i32").reads(&[EXEC]),
    op("v_cls_i32_e32", "v.cls.i32", Valu, &[], WI32V_RI32VSCK, &[(&VOP1_2, 59)]).of("v_cls_i32").reads(&[EXEC]),
    op("v_cls_i32_e64", "v.cls.i32", Valu, &[], WI32V_RI32VSCK, &[(&VOP3_2, 443)]).of("v_cls_i32").reads(&[EXEC]),
    op("v_cls_i32_e64_dpp", "v.cls.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP3_DPP8_2, 443), (&VOP3_DPP8_2A, 443), (&VOP3_DPP16_2, 443)]).of("v_cls_i32").reads(&[EXEC]),
    op("v_clz_i32_u32", "v.clz.i32.u32", Valu, &[], WI32V_RI32VSCK, &[(&VOP1_2, 57), (&VOP3_2, 441)]).reads(&[EXEC]),
    op("v_clz_i32_u32_dpp", "v.clz.i32.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP1_DPP8_2, 57), (&VOP1_DPP8_2A, 57), (&VOP1_DPP16_2, 57)]).of("v_clz_i32_u32").reads(&[EXEC]),
    op("v_clz_i32_u32_e32", "v.clz.i32.u32", Valu, &[], WI32V_RI32VSCK, &[(&VOP1_2, 57)]).of("v_clz_i32_u32").reads(&[EXEC]),
    op("v_clz_i32_u32_e64", "v.clz.i32.u32", Valu, &[], WI32V_RI32VSCK, &[(&VOP3_2, 441)]).of("v_clz_i32_u32").reads(&[EXEC]),
    op("v_clz_i32_u32_e64_dpp", "v.clz.i32.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP3_DPP8_2, 441), (&VOP3_DPP8_2A, 441), (&VOP3_DPP16_2, 441)]).of("v_clz_i32_u32").reads(&[EXEC]),
    op("v_cmp_class_f16", "v.cmp.class.f16", Valu, &[], WI32S_RF16VSCKNM_RI16VSCKNM, &[(&VOPC_3, 125), (&VOP3_SDST_3, 125)]).reads(&[EXEC]),
    op("v_cmp_class_f16_dpp", "v.cmp.class.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RI16VNM, &[(&VOPC_DPP8_3, 125), (&VOPC_DPP8_3A, 125), (&VOPC_DPP16_3, 125)]).of("v_cmp_class_f16").reads(&[EXEC]),
    op("v_cmp_class_f16_e32", "v.cmp.class.f16", Valu, &[], WI32S_RF16VSCKNM_RI16VSCKNM, &[(&VOPC_3, 125)]).of("v_cmp_class_f16").reads(&[EXEC]),
    op("v_cmp_class_f16_e64", "v.cmp.class.f16", Valu, &[], WI32S_RF16VSCKNM_RI16VSCKNM, &[(&VOP3_SDST_3, 125)]).of("v_cmp_class_f16").reads(&[EXEC]),
    op("v_cmp_class_f16_e64_dpp", "v.cmp.class.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RI16VSCNM, &[(&VOP3_SDST_DPP8_3, 125), (&VOP3_SDST_DPP8_3A, 125), (&VOP3_SDST_DPP16_3, 125)]).of("v_cmp_class_f16").reads(&[EXEC]),
    op("v_cmp_class_f32", "v.cmp.class.f32", Valu, &[], WI32S_RF32VSCKNM_RI32VSCK, &[(&VOPC_3, 126), (&VOP3_SDST_3A, 126)]).reads(&[EXEC]),
    op("v_cmp_class_f32_dpp", "v.cmp.class.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RI32V, &[(&VOPC_DPP8_3, 126), (&VOPC_DPP8_3A, 126), (&VOPC_DPP16_3A, 126)]).of("v_cmp_class_f32").reads(&[EXEC]),
    op("v_cmp_class_f32_e32", "v.cmp.class.f32", Valu, &[], WI32S_RF32VSCKNM_RI32VSCK, &[(&VOPC_3, 126)]).of("v_cmp_class_f32").reads(&[EXEC]),
    op("v_cmp_class_f32_e64", "v.cmp.class.f32", Valu, &[], WI32S_RF32VSCKNM_RI32VSCK, &[(&VOP3_SDST_3A, 126)]).of("v_cmp_class_f32").reads(&[EXEC]),
    op("v_cmp_class_f32_e64_dpp", "v.cmp.class.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RI32VSC, &[(&VOP3_SDST_DPP8_3B, 126), (&VOP3_SDST_DPP8_3C, 126), (&VOP3_SDST_DPP16_3A, 126)]).of("v_cmp_class_f32").reads(&[EXEC]),
    op("v_cmp_class_f64", "v.cmp.class.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RI32VSCK, &[(&VOPC_3, 127), (&VOP3_SDST_3A, 127)]).reads(&[EXEC]),
    op("v_cmp_class_f64_e32", "v.cmp.class.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RI32VSCK, &[(&VOPC_3, 127)]).of("v_cmp_class_f64").reads(&[EXEC]),
    op("v_cmp_class_f64_e64", "v.cmp.class.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RI32VSCK, &[(&VOP3_SDST_3A, 127)]).of("v_cmp_class_f64").reads(&[EXEC]),
    op("v_cmp_eq_f16", "v.cmp.eq.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 2), (&VOP3_SDST_3, 2)]).reads(&[EXEC]),
    op("v_cmp_eq_f16_dpp", "v.cmp.eq.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 2), (&VOPC_DPP8_3A, 2), (&VOPC_DPP16_3, 2)]).of("v_cmp_eq_f16").reads(&[EXEC]),
    op("v_cmp_eq_f16_e32", "v.cmp.eq.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 2)]).of("v_cmp_eq_f16").reads(&[EXEC]),
    op("v_cmp_eq_f16_e64", "v.cmp.eq.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 2)]).of("v_cmp_eq_f16").reads(&[EXEC]),
    op("v_cmp_eq_f16_e64_dpp", "v.cmp.eq.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 2), (&VOP3_SDST_DPP8_3A, 2), (&VOP3_SDST_DPP16_3, 2)]).of("v_cmp_eq_f16").reads(&[EXEC]),
    op("v_cmp_eq_f32", "v.cmp.eq.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 18), (&VOP3_SDST_3B, 18)]).reads(&[EXEC]),
    op("v_cmp_eq_f32_dpp", "v.cmp.eq.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 18), (&VOPC_DPP8_3A, 18), (&VOPC_DPP16_3, 18)]).of("v_cmp_eq_f32").reads(&[EXEC]),
    op("v_cmp_eq_f32_e32", "v.cmp.eq.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 18)]).of("v_cmp_eq_f32").reads(&[EXEC]),
    op("v_cmp_eq_f32_e64", "v.cmp.eq.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 18)]).of("v_cmp_eq_f32").reads(&[EXEC]),
    op("v_cmp_eq_f32_e64_dpp", "v.cmp.eq.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 18), (&VOP3_SDST_DPP8_3E, 18), (&VOP3_SDST_DPP16_3B, 18)]).of("v_cmp_eq_f32").reads(&[EXEC]),
    op("v_cmp_eq_f64", "v.cmp.eq.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 34), (&VOP3_SDST_3B, 34)]).reads(&[EXEC]),
    op("v_cmp_eq_f64_e32", "v.cmp.eq.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 34)]).of("v_cmp_eq_f64").reads(&[EXEC]),
    op("v_cmp_eq_f64_e64", "v.cmp.eq.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 34)]).of("v_cmp_eq_f64").reads(&[EXEC]),
    op("v_cmp_eq_i16", "v.cmp.eq.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 50), (&VOP3_SDST_3C, 50)]).reads(&[EXEC]),
    op("v_cmp_eq_i16_dpp", "v.cmp.eq.i16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 50), (&VOPC_DPP8_3A, 50), (&VOPC_DPP16_3B, 50)]).of("v_cmp_eq_i16").reads(&[EXEC]),
    op("v_cmp_eq_i16_e32", "v.cmp.eq.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 50)]).of("v_cmp_eq_i16").reads(&[EXEC]),
    op("v_cmp_eq_i16_e64", "v.cmp.eq.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 50)]).of("v_cmp_eq_i16").reads(&[EXEC]),
    op("v_cmp_eq_i16_e64_dpp", "v.cmp.eq.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 50), (&VOP3_SDST_DPP8_3G, 50), (&VOP3_SDST_DPP16_3C, 50)]).of("v_cmp_eq_i16").reads(&[EXEC]),
    op("v_cmp_eq_i32", "v.cmp.eq.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 66), (&VOP3_SDST_3D, 66)]).calc(Equal(TOP / 2), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_eq_i32_dpp", "v.cmp.eq.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 66), (&VOPC_DPP8_3A, 66), (&VOPC_DPP16_3B, 66)]).of("v_cmp_eq_i32").reads(&[EXEC]),
    op("v_cmp_eq_i32_e32", "v.cmp.eq.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 66)]).of("v_cmp_eq_i32").calc(Equal(TOP / 2), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_eq_i32_e64", "v.cmp.eq.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 66)]).of("v_cmp_eq_i32").calc(Equal(TOP / 2), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_eq_i32_e64_dpp", "v.cmp.eq.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 66), (&VOP3_SDST_DPP8_3I, 66), (&VOP3_SDST_DPP16_3D, 66)]).of("v_cmp_eq_i32").reads(&[EXEC]),
    op("v_cmp_eq_i64", "v.cmp.eq.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 82), (&VOP3_SDST_3D, 82)]).reads(&[EXEC]),
    op("v_cmp_eq_i64_e32", "v.cmp.eq.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 82)]).of("v_cmp_eq_i64").reads(&[EXEC]),
    op("v_cmp_eq_i64_e64", "v.cmp.eq.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOP3_SDST_3D, 82)]).of("v_cmp_eq_i64").reads(&[EXEC]),
    op("v_cmp_eq_u16", "v.cmp.eq.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 58), (&VOP3_SDST_3C, 58)]).reads(&[EXEC]),
    op("v_cmp_eq_u16_dpp", "v.cmp.eq.u16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 58), (&VOPC_DPP8_3A, 58), (&VOPC_DPP16_3B, 58)]).of("v_cmp_eq_u16").reads(&[EXEC]),
    op("v_cmp_eq_u16_e32", "v.cmp.eq.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 58)]).of("v_cmp_eq_u16").reads(&[EXEC]),
    op("v_cmp_eq_u16_e64", "v.cmp.eq.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 58)]).of("v_cmp_eq_u16").reads(&[EXEC]),
    op("v_cmp_eq_u16_e64_dpp", "v.cmp.eq.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 58), (&VOP3_SDST_DPP8_3G, 58), (&VOP3_SDST_DPP16_3C, 58)]).of("v_cmp_eq_u16").reads(&[EXEC]),
    op("v_cmp_eq_u32", "v.cmp.eq.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 74), (&VOP3_SDST_3D, 74)]).calc(Equal(TOP), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_eq_u32_dpp", "v.cmp.eq.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 74), (&VOPC_DPP8_3A, 74), (&VOPC_DPP16_3B, 74)]).of("v_cmp_eq_u32").reads(&[EXEC]),
    op("v_cmp_eq_u32_e32", "v.cmp.eq.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 74)]).of("v_cmp_eq_u32").calc(Equal(TOP), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_eq_u32_e64", "v.cmp.eq.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 74)]).of("v_cmp_eq_u32").calc(Equal(TOP), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_eq_u32_e64_dpp", "v.cmp.eq.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 74), (&VOP3_SDST_DPP8_3I, 74), (&VOP3_SDST_DPP16_3D, 74)]).of("v_cmp_eq_u32").reads(&[EXEC]),
    op("v_cmp_eq_u64", "v.cmp.eq.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 90), (&VOP3_SDST_3D, 90)]).reads(&[EXEC]),
    op("v_cmp_eq_u64_e32", "v.cmp.eq.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 90)]).of("v_cmp_eq_u64").reads(&[EXEC]),
    op("v_cmp_eq_u64_e64", "v.cmp.eq.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOP3_SDST_3D, 90)]).of("v_cmp_eq_u64").reads(&[EXEC]),
    op("v_cmp_ge_f16", "v.cmp.ge.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 6), (&VOP3_SDST_3, 6)]).reads(&[EXEC]),
    op("v_cmp_ge_f16_dpp", "v.cmp.ge.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 6), (&VOPC_DPP8_3A, 6), (&VOPC_DPP16_3, 6)]).of("v_cmp_ge_f16").reads(&[EXEC]),
    op("v_cmp_ge_f16_e32", "v.cmp.ge.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 6)]).of("v_cmp_ge_f16").reads(&[EXEC]),
    op("v_cmp_ge_f16_e64", "v.cmp.ge.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 6)]).of("v_cmp_ge_f16").reads(&[EXEC]),
    op("v_cmp_ge_f16_e64_dpp", "v.cmp.ge.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 6), (&VOP3_SDST_DPP8_3A, 6), (&VOP3_SDST_DPP16_3, 6)]).of("v_cmp_ge_f16").reads(&[EXEC]),
    op("v_cmp_ge_f32", "v.cmp.ge.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 22), (&VOP3_SDST_3B, 22)]).reads(&[EXEC]),
    op("v_cmp_ge_f32_dpp", "v.cmp.ge.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 22), (&VOPC_DPP8_3A, 22), (&VOPC_DPP16_3, 22)]).of("v_cmp_ge_f32").reads(&[EXEC]),
    op("v_cmp_ge_f32_e32", "v.cmp.ge.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 22)]).of("v_cmp_ge_f32").reads(&[EXEC]),
    op("v_cmp_ge_f32_e64", "v.cmp.ge.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 22)]).of("v_cmp_ge_f32").reads(&[EXEC]),
    op("v_cmp_ge_f32_e64_dpp", "v.cmp.ge.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 22), (&VOP3_SDST_DPP8_3E, 22), (&VOP3_SDST_DPP16_3B, 22)]).of("v_cmp_ge_f32").reads(&[EXEC]),
    op("v_cmp_ge_f64", "v.cmp.ge.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 38), (&VOP3_SDST_3B, 38)]).reads(&[EXEC]),
    op("v_cmp_ge_f64_e32", "v.cmp.ge.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 38)]).of("v_cmp_ge_f64").reads(&[EXEC]),
    op("v_cmp_ge_f64_e64", "v.cmp.ge.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 38)]).of("v_cmp_ge_f64").reads(&[EXEC]),
    op("v_cmp_ge_i16", "v.cmp.ge.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 54), (&VOP3_SDST_3C, 54)]).reads(&[EXEC]),
    op("v_cmp_ge_i16_dpp", "v.cmp.ge.i16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 54), (&VOPC_DPP8_3A, 54), (&VOPC_DPP16_3B, 54)]).of("v_cmp_ge_i16").reads(&[EXEC]),
    op("v_cmp_ge_i16_e32", "v.cmp.ge.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 54)]).of("v_cmp_ge_i16").reads(&[EXEC]),
    op("v_cmp_ge_i16_e64", "v.cmp.ge.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 54)]).of("v_cmp_ge_i16").reads(&[EXEC]),
    op("v_cmp_ge_i16_e64_dpp", "v.cmp.ge.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 54), (&VOP3_SDST_DPP8_3G, 54), (&VOP3_SDST_DPP16_3C, 54)]).of("v_cmp_ge_i16").reads(&[EXEC]),
    op("v_cmp_ge_i32", "v.cmp.ge.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 70), (&VOP3_SDST_3D, 70)]).calc(LessEqual(TOP / 2), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_ge_i32_dpp", "v.cmp.ge.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 70), (&VOPC_DPP8_3A, 70), (&VOPC_DPP16_3B, 70)]).of("v_cmp_ge_i32").reads(&[EXEC]),
    op("v_cmp_ge_i32_e32", "v.cmp.ge.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 70)]).of("v_cmp_ge_i32").calc(LessEqual(TOP / 2), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_ge_i32_e64", "v.cmp.ge.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 70)]).of("v_cmp_ge_i32").calc(LessEqual(TOP / 2), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_ge_i32_e64_dpp", "v.cmp.ge.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 70), (&VOP3_SDST_DPP8_3I, 70), (&VOP3_SDST_DPP16_3D, 70)]).of("v_cmp_ge_i32").reads(&[EXEC]),
    op("v_cmp_ge_i64", "v.cmp.ge.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 86), (&VOP3_SDST_3D, 86)]).reads(&[EXEC]),
    op("v_cmp_ge_i64_e32", "v.cmp.ge.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 86)]).of("v_cmp_ge_i64").reads(&[EXEC]),
    op("v_cmp_ge_i64_e64", "v.cmp.ge.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOP3_SDST_3D, 86)]).of("v_cmp_ge_i64").reads(&[EXEC]),
    op("v_cmp_ge_u16", "v.cmp.ge.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 62), (&VOP3_SDST_3C, 62)]).reads(&[EXEC]),
    op("v_cmp_ge_u16_dpp", "v.cmp.ge.u16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 62), (&VOPC_DPP8_3A, 62), (&VOPC_DPP16_3B, 62)]).of("v_cmp_ge_u16").reads(&[EXEC]),
    op("v_cmp_ge_u16_e32", "v.cmp.ge.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 62)]).of("v_cmp_ge_u16").reads(&[EXEC]),
    op("v_cmp_ge_u16_e64", "v.cmp.ge.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 62)]).of("v_cmp_ge_u16").reads(&[EXEC]),
    op("v_cmp_ge_u16_e64_dpp", "v.cmp.ge.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 62), (&VOP3_SDST_DPP8_3G, 62), (&VOP3_SDST_DPP16_3C, 62)]).of("v_cmp_ge_u16").reads(&[EXEC]),
    op("v_cmp_ge_u32", "v.cmp.ge.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 78), (&VOP3_SDST_3D, 78)]).calc(LessEqual(TOP), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_ge_u32_dpp", "v.cmp.ge.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 78), (&VOPC_DPP8_3A, 78), (&VOPC_DPP16_3B, 78)]).of("v_cmp_ge_u32").reads(&[EXEC]),
    op("v_cmp_ge_u32_e32", "v.cmp.ge.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 78)]).of("v_cmp_ge_u32").calc(LessEqual(TOP), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_ge_u32_e64", "v.cmp.ge.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 78)]).of("v_cmp_ge_u32").calc(LessEqual(TOP), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_ge_u32_e64_dpp", "v.cmp.ge.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 78), (&VOP3_SDST_DPP8_3I, 78), (&VOP3_SDST_DPP16_3D, 78)]).of("v_cmp_ge_u32").reads(&[EXEC]),
    op("v_cmp_ge_u64", "v.cmp.ge.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 94), (&VOP3_SDST_3D, 94)]).reads(&[EXEC]),
    op("v_cmp_ge_u64_e32", "v.cmp.ge.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 94)]).of("v_cmp_ge_u64").reads(&[EXEC]),
    op("v_cmp_ge_u64_e64", "v.cmp.ge.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOP3_SDST_3D, 94)]).of("v_cmp_ge_u64").reads(&[EXEC]),
    op("v_cmp_gt_f16", "v.cmp.gt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 4), (&VOP3_SDST_3, 4)]).reads(&[EXEC]),
    op("v_cmp_gt_f16_dpp", "v.cmp.gt.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 4), (&VOPC_DPP8_3A, 4), (&VOPC_DPP16_3, 4)]).of("v_cmp_gt_f16").reads(&[EXEC]),
    op("v_cmp_gt_f16_e32", "v.cmp.gt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 4)]).of("v_cmp_gt_f16").reads(&[EXEC]),
    op("v_cmp_gt_f16_e64", "v.cmp.gt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 4)]).of("v_cmp_gt_f16").reads(&[EXEC]),
    op("v_cmp_gt_f16_e64_dpp", "v.cmp.gt.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 4), (&VOP3_SDST_DPP8_3A, 4), (&VOP3_SDST_DPP16_3, 4)]).of("v_cmp_gt_f16").reads(&[EXEC]),
    op("v_cmp_gt_f32", "v.cmp.gt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 20), (&VOP3_SDST_3B, 20)]).reads(&[EXEC]),
    op("v_cmp_gt_f32_dpp", "v.cmp.gt.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 20), (&VOPC_DPP8_3A, 20), (&VOPC_DPP16_3, 20)]).of("v_cmp_gt_f32").reads(&[EXEC]),
    op("v_cmp_gt_f32_e32", "v.cmp.gt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 20)]).of("v_cmp_gt_f32").reads(&[EXEC]),
    op("v_cmp_gt_f32_e64", "v.cmp.gt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 20)]).of("v_cmp_gt_f32").reads(&[EXEC]),
    op("v_cmp_gt_f32_e64_dpp", "v.cmp.gt.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 20), (&VOP3_SDST_DPP8_3E, 20), (&VOP3_SDST_DPP16_3B, 20)]).of("v_cmp_gt_f32").reads(&[EXEC]),
    op("v_cmp_gt_f64", "v.cmp.gt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 36), (&VOP3_SDST_3B, 36)]).reads(&[EXEC]),
    op("v_cmp_gt_f64_e32", "v.cmp.gt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 36)]).of("v_cmp_gt_f64").reads(&[EXEC]),
    op("v_cmp_gt_f64_e64", "v.cmp.gt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 36)]).of("v_cmp_gt_f64").reads(&[EXEC]),
    op("v_cmp_gt_i16", "v.cmp.gt.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 52), (&VOP3_SDST_3C, 52)]).reads(&[EXEC]),
    op("v_cmp_gt_i16_dpp", "v.cmp.gt.i16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 52), (&VOPC_DPP8_3A, 52), (&VOPC_DPP16_3B, 52)]).of("v_cmp_gt_i16").reads(&[EXEC]),
    op("v_cmp_gt_i16_e32", "v.cmp.gt.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 52)]).of("v_cmp_gt_i16").reads(&[EXEC]),
    op("v_cmp_gt_i16_e64", "v.cmp.gt.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 52)]).of("v_cmp_gt_i16").reads(&[EXEC]),
    op("v_cmp_gt_i16_e64_dpp", "v.cmp.gt.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 52), (&VOP3_SDST_DPP8_3G, 52), (&VOP3_SDST_DPP16_3C, 52)]).of("v_cmp_gt_i16").reads(&[EXEC]),
    op("v_cmp_gt_i32", "v.cmp.gt.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 68), (&VOP3_SDST_3D, 68)]).calc(Less(TOP / 2), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_gt_i32_dpp", "v.cmp.gt.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 68), (&VOPC_DPP8_3A, 68), (&VOPC_DPP16_3B, 68)]).of("v_cmp_gt_i32").reads(&[EXEC]),
    op("v_cmp_gt_i32_e32", "v.cmp.gt.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 68)]).of("v_cmp_gt_i32").calc(Less(TOP / 2), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_gt_i32_e64", "v.cmp.gt.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 68)]).of("v_cmp_gt_i32").calc(Less(TOP / 2), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_gt_i32_e64_dpp", "v.cmp.gt.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 68), (&VOP3_SDST_DPP8_3I, 68), (&VOP3_SDST_DPP16_3D, 68)]).of("v_cmp_gt_i32").reads(&[EXEC]),
    op("v_cmp_gt_i64", "v.cmp.gt.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 84), (&VOP3_SDST_3D, 84)]).reads(&[EXEC]),
    op("v_cmp_gt_i64_e32", "v.cmp.gt.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 84)]).of("v_cmp_gt_i64").reads(&[EXEC]),
    op("v_cmp_gt_i64_e64", "v.cmp.gt.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOP3_SDST_3D, 84)]).of("v_cmp_gt_i64").reads(&[EXEC]),
    op("v_cmp_gt_u16", "v.cmp.gt.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 60), (&VOP3_SDST_3C, 60)]).reads(&[EXEC]),
    op("v_cmp_gt_u16_dpp", "v.cmp.gt.u16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 60), (&VOPC_DPP8_3A, 60), (&VOPC_DPP16_3B, 60)]).of("v_cmp_gt_u16").reads(&[EXEC]),
    op("v_cmp_gt_u16_e32", "v.cmp.gt.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 60)]).of("v_cmp_gt_u16").reads(&[EXEC]),
    op("v_cmp_gt_u16_e64", "v.cmp.gt.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 60)]).of("v_cmp_gt_u16").reads(&[EXEC]),
    op("v_cmp_gt_u16_e64_dpp", "v.cmp.gt.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 60), (&VOP3_SDST_DPP8_3G, 60), (&VOP3_SDST_DPP16_3C, 60)]).of("v_cmp_gt_u16").reads(&[EXEC]),
    op("v_cmp_gt_u32", "v.cmp.gt.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 76), (&VOP3_SDST_3D, 76)]).calc(Less(TOP), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_gt_u32_dpp", "v.cmp.gt.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 76), (&VOPC_DPP8_3A, 76), (&VOPC_DPP16_3B, 76)]).of("v_cmp_gt_u32").reads(&[EXEC]),
    op("v_cmp_gt_u32_e32", "v.cmp.gt.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 76)]).of("v_cmp_gt_u32").calc(Less(TOP), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_gt_u32_e64", "v.cmp.gt.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 76)]).of("v_cmp_gt_u32").calc(Less(TOP), [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_cmp_gt_u32_e64_dpp", "v.cmp.gt.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 76), (&VOP3_SDST_DPP8_3I, 76), (&VOP3_SDST_DPP16_3D, 76)]).of("v_cmp_gt_u32").reads(&[EXEC]),
    op("v_cmp_gt_u64", "v.cmp.gt.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 92), (&VOP3_SDST_3D, 92)]).reads(&[EXEC]),
    op("v_cmp_gt_u64_e32", "v.cmp.gt.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 92)]).of("v_cmp_gt_u64").reads(&[EXEC]),
    op("v_cmp_gt_u64_e64", "v.cmp.gt.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOP3_SDST_3D, 92)]).of("v_cmp_gt_u64").reads(&[EXEC]),
    op("v_cmp_le_f16", "v.cmp.le.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 3), (&VOP3_SDST_3, 3)]).reads(&[EXEC]),
    op("v_cmp_le_f16_dpp", "v.cmp.le.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 3), (&VOPC_DPP8_3A, 3), (&VOPC_DPP16_3, 3)]).of("v_cmp_le_f16").reads(&[EXEC]),
    op("v_cmp_le_f16_e32", "v.cmp.le.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 3)]).of("v_cmp_le_f16").reads(&[EXEC]),
    op("v_cmp_le_f16_e64", "v.cmp.le.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 3)]).of("v_cmp_le_f16").reads(&[EXEC]),
    op("v_cmp_le_f16_e64_dpp", "v.cmp.le.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 3), (&VOP3_SDST_DPP8_3A, 3), (&VOP3_SDST_DPP16_3, 3)]).of("v_cmp_le_f16").reads(&[EXEC]),
    op("v_cmp_le_f32", "v.cmp.le.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 19), (&VOP3_SDST_3B, 19)]).reads(&[EXEC]),
    op("v_cmp_le_f32_dpp", "v.cmp.le.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 19), (&VOPC_DPP8_3A, 19), (&VOPC_DPP16_3, 19)]).of("v_cmp_le_f32").reads(&[EXEC]),
    op("v_cmp_le_f32_e32", "v.cmp.le.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 19)]).of("v_cmp_le_f32").reads(&[EXEC]),
    op("v_cmp_le_f32_e64", "v.cmp.le.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 19)]).of("v_cmp_le_f32").reads(&[EXEC]),
    op("v_cmp_le_f32_e64_dpp", "v.cmp.le.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 19), (&VOP3_SDST_DPP8_3E, 19), (&VOP3_SDST_DPP16_3B, 19)]).of("v_cmp_le_f32").reads(&[EXEC]),
    op("v_cmp_le_f64", "v.cmp.le.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 35), (&VOP3_SDST_3B, 35)]).reads(&[EXEC]),
    op("v_cmp_le_f64_e32", "v.cmp.le.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 35)]).of("v_cmp_le_f64").reads(&[EXEC]),
    op("v_cmp_le_f64_e64", "v.cmp.le.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 35)]).of("v_cmp_le_f64").reads(&[EXEC]),
    op("v_cmp_le_i16", "v.cmp.le.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 51), (&VOP3_SDST_3C, 51)]).reads(&[EXEC]),
    op("v_cmp_le_i16_dpp", "v.cmp.le.i16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 51), (&VOPC_DPP8_3A, 51), (&VOPC_DPP16_3B, 51)]).of("v_cmp_le_i16").reads(&[EXEC]),
    op("v_cmp_le_i16_e32", "v.cmp.le.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 51)]).of("v_cmp_le_i16").reads(&[EXEC]),
    op("v_cmp_le_i16_e64", "v.cmp.le.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 51)]).of("v_cmp_le_i16").reads(&[EXEC]),
    op("v_cmp_le_i16_e64_dpp", "v.cmp.le.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 51), (&VOP3_SDST_DPP8_3G, 51), (&VOP3_SDST_DPP16_3C, 51)]).of("v_cmp_le_i16").reads(&[EXEC]),
    op("v_cmp_le_i32", "v.cmp.le.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 67), (&VOP3_SDST_3D, 67)]).calc(LessEqual(TOP / 2), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_le_i32_dpp", "v.cmp.le.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 67), (&VOPC_DPP8_3A, 67), (&VOPC_DPP16_3B, 67)]).of("v_cmp_le_i32").reads(&[EXEC]),
    op("v_cmp_le_i32_e32", "v.cmp.le.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 67)]).of("v_cmp_le_i32").calc(LessEqual(TOP / 2), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_le_i32_e64", "v.cmp.le.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 67)]).of("v_cmp_le_i32").calc(LessEqual(TOP / 2), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_le_i32_e64_dpp", "v.cmp.le.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 67), (&VOP3_SDST_DPP8_3I, 67), (&VOP3_SDST_DPP16_3D, 67)]).of("v_cmp_le_i32").reads(&[EXEC]),
    op("v_cmp_le_i64", "v.cmp.le.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 83), (&VOP3_SDST_3D, 83)]).reads(&[EXEC]),
    op("v_cmp_le_i64_e32", "v.cmp.le.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 83)]).of("v_cmp_le_i64").reads(&[EXEC]),
    op("v_cmp_le_i64_e64", "v.cmp.le.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOP3_SDST_3D, 83)]).of("v_cmp_le_i64").reads(&[EXEC]),
    op("v_cmp_le_u16", "v.cmp.le.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 59), (&VOP3_SDST_3C, 59)]).reads(&[EXEC]),
    op("v_cmp_le_u16_dpp", "v.cmp.le.u16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 59), (&VOPC_DPP8_3A, 59), (&VOPC_DPP16_3B, 59)]).of("v_cmp_le_u16").reads(&[EXEC]),
    op("v_cmp_le_u16_e32", "v.cmp.le.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 59)]).of("v_cmp_le_u16").reads(&[EXEC]),
    op("v_cmp_le_u16_e64", "v.cmp.le.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 59)]).of("v_cmp_le_u16").reads(&[EXEC]),
    op("v_cmp_le_u16_e64_dpp", "v.cmp.le.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 59), (&VOP3_SDST_DPP8_3G, 59), (&VOP3_SDST_DPP16_3C, 59)]).of("v_cmp_le_u16").reads(&[EXEC]),
    op("v_cmp_le_u32", "v.cmp.le.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 75), (&VOP3_SDST_3D, 75)]).calc(LessEqual(TOP), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_le_u32_dpp", "v.cmp.le.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 75), (&VOPC_DPP8_3A, 75), (&VOPC_DPP16_3B, 75)]).of("v_cmp_le_u32").reads(&[EXEC]),
    op("v_cmp_le_u32_e32", "v.cmp.le.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 75)]).of("v_cmp_le_u32").calc(LessEqual(TOP), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_le_u32_e64", "v.cmp.le.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 75)]).of("v_cmp_le_u32").calc(LessEqual(TOP), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_le_u32_e64_dpp", "v.cmp.le.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 75), (&VOP3_SDST_DPP8_3I, 75), (&VOP3_SDST_DPP16_3D, 75)]).of("v_cmp_le_u32").reads(&[EXEC]),
    op("v_cmp_le_u64", "v.cmp.le.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 91), (&VOP3_SDST_3D, 91)]).reads(&[EXEC]),
    op("v_cmp_le_u64_e32", "v.cmp.le.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 91)]).of("v_cmp_le_u64").reads(&[EXEC]),
    op("v_cmp_le_u64_e64", "v.cmp.le.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOP3_SDST_3D, 91)]).of("v_cmp_le_u64").reads(&[EXEC]),
    op("v_cmp_lg_f16", "v.cmp.lg.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 5), (&VOP3_SDST_3, 5)]).reads(&[EXEC]),
    op("v_cmp_lg_f16_dpp", "v.cmp.lg.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 5), (&VOPC_DPP8_3A, 5), (&VOPC_DPP16_3, 5)]).of("v_cmp_lg_f16").reads(&[EXEC]),
    op("v_cmp_lg_f16_e32", "v.cmp.lg.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 5)]).of("v_cmp_lg_f16").reads(&[EXEC]),
    op("v_cmp_lg_f16_e64", "v.cmp.lg.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 5)]).of("v_cmp_lg_f16").reads(&[EXEC]),
    op("v_cmp_lg_f16_e64_dpp", "v.cmp.lg.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 5), (&VOP3_SDST_DPP8_3A, 5), (&VOP3_SDST_DPP16_3, 5)]).of("v_cmp_lg_f16").reads(&[EXEC]),
    op("v_cmp_lg_f32", "v.cmp.lg.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 21), (&VOP3_SDST_3B, 21)]).reads(&[EXEC]),
    op("v_cmp_lg_f32_dpp", "v.cmp.lg.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 21), (&VOPC_DPP8_3A, 21), (&VOPC_DPP16_3, 21)]).of("v_cmp_lg_f32").reads(&[EXEC]),
    op("v_cmp_lg_f32_e32", "v.cmp.lg.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 21)]).of("v_cmp_lg_f32").reads(&[EXEC]),
    op("v_cmp_lg_f32_e64", "v.cmp.lg.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 21)]).of("v_cmp_lg_f32").reads(&[EXEC]),
    op("v_cmp_lg_f32_e64_dpp", "v.cmp.lg.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 21), (&VOP3_SDST_DPP8_3E, 21), (&VOP3_SDST_DPP16_3B, 21)]).of("v_cmp_lg_f32").reads(&[EXEC]),
    op("v_cmp_lg_f64", "v.cmp.lg.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 37), (&VOP3_SDST_3B, 37)]).reads(&[EXEC]),
    op("v_cmp_lg_f64_e32", "v.cmp.lg.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 37)]).of("v_cmp_lg_f64").reads(&[EXEC]),
    op("v_cmp_lg_f64_e64", "v.cmp.lg.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 37)]).of("v_cmp_lg_f64").reads(&[EXEC]),
    op("v_cmp_lt_f16", "v.cmp.lt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 1), (&VOP3_SDST_3, 1)]).reads(&[EXEC]),
    op("v_cmp_lt_f16_dpp", "v.cmp.lt.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 1), (&VOPC_DPP8_3A, 1), (&VOPC_DPP16_3, 1)]).of("v_cmp_lt_f16").reads(&[EXEC]),
    op("v_cmp_lt_f16_e32", "v.cmp.lt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 1)]).of("v_cmp_lt_f16").reads(&[EXEC]),
    op("v_cmp_lt_f16_e64", "v.cmp.lt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 1)]).of("v_cmp_lt_f16").reads(&[EXEC]),
    op("v_cmp_lt_f16_e64_dpp", "v.cmp.lt.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 1), (&VOP3_SDST_DPP8_3A, 1), (&VOP3_SDST_DPP16_3, 1)]).of("v_cmp_lt_f16").reads(&[EXEC]),
    op("v_cmp_lt_f32", "v.cmp.lt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 17), (&VOP3_SDST_3B, 17)]).reads(&[EXEC]),
    op("v_cmp_lt_f32_dpp", "v.cmp.lt.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 17), (&VOPC_DPP8_3A, 17), (&VOPC_DPP16_3, 17)]).of("v_cmp_lt_f32").reads(&[EXEC]),
    op("v_cmp_lt_f32_e32", "v.cmp.lt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 17)]).of("v_cmp_lt_f32").reads(&[EXEC]),
    op("v_cmp_lt_f32_e64", "v.cmp.lt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 17)]).of("v_cmp_lt_f32").reads(&[EXEC]),
    op("v_cmp_lt_f32_e64_dpp", "v.cmp.lt.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 17), (&VOP3_SDST_DPP8_3E, 17), (&VOP3_SDST_DPP16_3B, 17)]).of("v_cmp_lt_f32").reads(&[EXEC]),
    op("v_cmp_lt_f64", "v.cmp.lt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 33), (&VOP3_SDST_3B, 33)]).reads(&[EXEC]),
    op("v_cmp_lt_f64_e32", "v.cmp.lt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 33)]).of("v_cmp_lt_f64").reads(&[EXEC]),
    op("v_cmp_lt_f64_e64", "v.cmp.lt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 33)]).of("v_cmp_lt_f64").reads(&[EXEC]),
    op("v_cmp_lt_i16", "v.cmp.lt.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 49), (&VOP3_SDST_3C, 49)]).reads(&[EXEC]),
    op("v_cmp_lt_i16_dpp", "v.cmp.lt.i16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 49), (&VOPC_DPP8_3A, 49), (&VOPC_DPP16_3B, 49)]).of("v_cmp_lt_i16").reads(&[EXEC]),
    op("v_cmp_lt_i16_e32", "v.cmp.lt.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 49)]).of("v_cmp_lt_i16").reads(&[EXEC]),
    op("v_cmp_lt_i16_e64", "v.cmp.lt.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 49)]).of("v_cmp_lt_i16").reads(&[EXEC]),
    op("v_cmp_lt_i16_e64_dpp", "v.cmp.lt.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 49), (&VOP3_SDST_DPP8_3G, 49), (&VOP3_SDST_DPP16_3C, 49)]).of("v_cmp_lt_i16").reads(&[EXEC]),
    op("v_cmp_lt_i32", "v.cmp.lt.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 65), (&VOP3_SDST_3D, 65)]).calc(Less(TOP / 2), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_lt_i32_dpp", "v.cmp.lt.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 65), (&VOPC_DPP8_3A, 65), (&VOPC_DPP16_3B, 65)]).of("v_cmp_lt_i32").reads(&[EXEC]),
    op("v_cmp_lt_i32_e32", "v.cmp.lt.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 65)]).of("v_cmp_lt_i32").calc(Less(TOP / 2), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_lt_i32_e64", "v.cmp.lt.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 65)]).of("v_cmp_lt_i32").calc(Less(TOP / 2), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_lt_i32_e64_dpp", "v.cmp.lt.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 65), (&VOP3_SDST_DPP8_3I, 65), (&VOP3_SDST_DPP16_3D, 65)]).of("v_cmp_lt_i32").reads(&[EXEC]),
    op("v_cmp_lt_i64", "v.cmp.lt.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 81), (&VOP3_SDST_3D, 81)]).reads(&[EXEC]),
    op("v_cmp_lt_i64_e32", "v.cmp.lt.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 81)]).of("v_cmp_lt_i64").reads(&[EXEC]),
    op("v_cmp_lt_i64_e64", "v.cmp.lt.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOP3_SDST_3D, 81)]).of("v_cmp_lt_i64").reads(&[EXEC]),
    op("v_cmp_lt_u16", "v.cmp.lt.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 57), (&VOP3_SDST_3C, 57)]).reads(&[EXEC]),
    op("v_cmp_lt_u16_dpp", "v.cmp.lt.u16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 57), (&VOPC_DPP8_3A, 57), (&VOPC_DPP16_3B, 57)]).of("v_cmp_lt_u16").reads(&[EXEC]),
    op("v_cmp_lt_u16_e32", "v.cmp.lt.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 57)]).of("v_cmp_lt_u16").reads(&[EXEC]),
    op("v_cmp_lt_u16_e64", "v.cmp.lt.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 57)]).of("v_cmp_lt_u16").reads(&[EXEC]),
    op("v_cmp_lt_u16_e64_dpp", "v.cmp.lt.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 57), (&VOP3_SDST_DPP8_3G, 57), (&VOP3_SDST_DPP16_3C, 57)]).of("v_cmp_lt_u16").reads(&[EXEC]),
    op("v_cmp_lt_u32", "v.cmp.lt.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 73), (&VOP3_SDST_3D, 73)]).calc(Less(TOP), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_lt_u32_dpp", "v.cmp.lt.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 73), (&VOPC_DPP8_3A, 73), (&VOPC_DPP16_3B, 73)]).of("v_cmp_lt_u32").reads(&[EXEC]),
    op("v_cmp_lt_u32_e32", "v.cmp.lt.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 73)]).of("v_cmp_lt_u32").calc(Less(TOP), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_lt_u32_e64", "v.cmp.lt.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 73)]).of("v_cmp_lt_u32").calc(Less(TOP), [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cmp_lt_u32_e64_dpp", "v.cmp.lt.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 73), (&VOP3_SDST_DPP8_3I, 73), (&VOP3_SDST_DPP16_3D, 73)]).of("v_cmp_lt_u32").reads(&[EXEC]),
    op("v_cmp_lt_u64", "v.cmp.lt.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 89), (&VOP3_SDST_3D, 89)]).reads(&[EXEC]),
    op("v_cmp_lt_u64_e32", "v.cmp.lt.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 89)]).of("v_cmp_lt_u64").reads(&[EXEC]),
    op("v_cmp_lt_u64_e64", "v.cmp.lt.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOP3_SDST_3D, 89)]).of("v_cmp_lt_u64").reads(&[EXEC]),
    op("v_cmp_ne_i16", "v.cmp.ne.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 53), (&VOP3_SDST_3C, 53)]).reads(&[EXEC]),
    op("v_cmp_ne_i16_dpp", "v.cmp.ne.i16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 53), (&VOPC_DPP8_3A, 53), (&VOPC_DPP16_3B, 53)]).of("v_cmp_ne_i16").reads(&[EXEC]),
    op("v_cmp_ne_i16_e32", "v.cmp.ne.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 53)]).of("v_cmp_ne_i16").reads(&[EXEC]),
    op("v_cmp_ne_i16_e64", "v.cmp.ne.i16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 53)]).of("v_cmp_ne_i16").reads(&[EXEC]),
    op("v_cmp_ne_i16_e64_dpp", "v.cmp.ne.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 53), (&VOP3_SDST_DPP8_3G, 53), (&VOP3_SDST_DPP16_3C, 53)]).of("v_cmp_ne_i16").reads(&[EXEC]),
    op("v_cmp_ne_i32", "v.cmp.ne.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 69), (&VOP3_SDST_3D, 69)]).reads(&[EXEC]),
    op("v_cmp_ne_i32_dpp", "v.cmp.ne.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 69), (&VOPC_DPP8_3A, 69), (&VOPC_DPP16_3B, 69)]).of("v_cmp_ne_i32").reads(&[EXEC]),
    op("v_cmp_ne_i32_e32", "v.cmp.ne.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 69)]).of("v_cmp_ne_i32").reads(&[EXEC]),
    op("v_cmp_ne_i32_e64", "v.cmp.ne.i32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 69)]).of("v_cmp_ne_i32").reads(&[EXEC]),
    op("v_cmp_ne_i32_e64_dpp", "v.cmp.ne.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 69), (&VOP3_SDST_DPP8_3I, 69), (&VOP3_SDST_DPP16_3D, 69)]).of("v_cmp_ne_i32").reads(&[EXEC]),
    op("v_cmp_ne_i64", "v.cmp.ne.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 85), (&VOP3_SDST_3D, 85)]).reads(&[EXEC]),
    op("v_cmp_ne_i64_e32", "v.cmp.ne.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOPC_3, 85)]).of("v_cmp_ne_i64").reads(&[EXEC]),
    op("v_cmp_ne_i64_e64", "v.cmp.ne.i64", Valu, &[], WI32S_RS64VSCK_RS64VSCK, &[(&VOP3_SDST_3D, 85)]).of("v_cmp_ne_i64").reads(&[EXEC]),
    op("v_cmp_ne_u16", "v.cmp.ne.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 61), (&VOP3_SDST_3C, 61)]).reads(&[EXEC]),
    op("v_cmp_ne_u16_dpp", "v.cmp.ne.u16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16V, &[(&VOPC_DPP8_3, 61), (&VOPC_DPP8_3A, 61), (&VOPC_DPP16_3B, 61)]).of("v_cmp_ne_u16").reads(&[EXEC]),
    op("v_cmp_ne_u16_e32", "v.cmp.ne.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOPC_3, 61)]).of("v_cmp_ne_u16").reads(&[EXEC]),
    op("v_cmp_ne_u16_e64", "v.cmp.ne.u16", Valu, &[], WI32S_RI16VSCK_RI16VSCK, &[(&VOP3_SDST_3C, 61)]).of("v_cmp_ne_u16").reads(&[EXEC]),
    op("v_cmp_ne_u16_e64_dpp", "v.cmp.ne.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_3F, 61), (&VOP3_SDST_DPP8_3G, 61), (&VOP3_SDST_DPP16_3C, 61)]).of("v_cmp_ne_u16").reads(&[EXEC]),
    op("v_cmp_ne_u32", "v.cmp.ne.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 77), (&VOP3_SDST_3D, 77)]).reads(&[EXEC]),
    op("v_cmp_ne_u32_dpp", "v.cmp.ne.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32V, &[(&VOPC_DPP8_3, 77), (&VOPC_DPP8_3A, 77), (&VOPC_DPP16_3B, 77)]).of("v_cmp_ne_u32").reads(&[EXEC]),
    op("v_cmp_ne_u32_e32", "v.cmp.ne.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOPC_3, 77)]).of("v_cmp_ne_u32").reads(&[EXEC]),
    op("v_cmp_ne_u32_e64", "v.cmp.ne.u32", Valu, &[], WI32S_RI32VSCK_RI32VSCK, &[(&VOP3_SDST_3D, 77)]).of("v_cmp_ne_u32").reads(&[EXEC]),
    op("v_cmp_ne_u32_e64_dpp", "v.cmp.ne.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_3H, 77), (&VOP3_SDST_DPP8_3I, 77), (&VOP3_SDST_DPP16_3D, 77)]).of("v_cmp_ne_u32").reads(&[EXEC]),
    op("v_cmp_ne_u64", "v.cmp.ne.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 93), (&VOP3_SDST_3D, 93)]).reads(&[EXEC]),
    op("v_cmp_ne_u64_e32", "v.cmp.ne.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOPC_3, 93)]).of("v_cmp_ne_u64").reads(&[EXEC]),
    op("v_cmp_ne_u64_e64", "v.cmp.ne.u64", Valu, &[], WI32S_RI64VSCK_RI64VSCK, &[(&VOP3_SDST_3D, 93)]).of("v_cmp_ne_u64").reads(&[EXEC]),
    op("v_cmp_neq_f16", "v.cmp.neq.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 13), (&VOP3_SDST_3, 13)]).reads(&[EXEC]),
    op("v_cmp_neq_f16_dpp", "v.cmp.neq.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 13), (&VOPC_DPP8_3A, 13), (&VOPC_DPP16_3, 13)]).of("v_cmp_neq_f16").reads(&[EXEC]),
    op("v_cmp_neq_f16_e32", "v.cmp.neq.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 13)]).of("v_cmp_neq_f16").reads(&[EXEC]),
    op("v_cmp_neq_f16_e64", "v.cmp.neq.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 13)]).of("v_cmp_neq_f16").reads(&[EXEC]),
    op("v_cmp_neq_f16_e64_dpp", "v.cmp.neq.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 13), (&VOP3_SDST_DPP8_3A, 13), (&VOP3_SDST_DPP16_3, 13)]).of("v_cmp_neq_f16").reads(&[EXEC]),
    op("v_cmp_neq_f32", "v.cmp.neq.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 29), (&VOP3_SDST_3B, 29)]).reads(&[EXEC]),
    op("v_cmp_neq_f32_dpp", "v.cmp.neq.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 29), (&VOPC_DPP8_3A, 29), (&VOPC_DPP16_3, 29)]).of("v_cmp_neq_f32").reads(&[EXEC]),
    op("v_cmp_neq_f32_e32", "v.cmp.neq.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 29)]).of("v_cmp_neq_f32").reads(&[EXEC]),
    op("v_cmp_neq_f32_e64", "v.cmp.neq.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 29)]).of("v_cmp_neq_f32").reads(&[EXEC]),
    op("v_cmp_neq_f32_e64_dpp", "v.cmp.neq.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 29), (&VOP3_SDST_DPP8_3E, 29), (&VOP3_SDST_DPP16_3B, 29)]).of("v_cmp_neq_f32").reads(&[EXEC]),
    op("v_cmp_neq_f64", "v.cmp.neq.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 45), (&VOP3_SDST_3B, 45)]).reads(&[EXEC]),
    op("v_cmp_neq_f64_e32", "v.cmp.neq.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 45)]).of("v_cmp_neq_f64").reads(&[EXEC]),
    op("v_cmp_neq_f64_e64", "v.cmp.neq.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 45)]).of("v_cmp_neq_f64").reads(&[EXEC]),
    op("v_cmp_nge_f16", "v.cmp.nge.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 9), (&VOP3_SDST_3, 9)]).reads(&[EXEC]),
    op("v_cmp_nge_f16_dpp", "v.cmp.nge.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 9), (&VOPC_DPP8_3A, 9), (&VOPC_DPP16_3, 9)]).of("v_cmp_nge_f16").reads(&[EXEC]),
    op("v_cmp_nge_f16_e32", "v.cmp.nge.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 9)]).of("v_cmp_nge_f16").reads(&[EXEC]),
    op("v_cmp_nge_f16_e64", "v.cmp.nge.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 9)]).of("v_cmp_nge_f16").reads(&[EXEC]),
    op("v_cmp_nge_f16_e64_dpp", "v.cmp.nge.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 9), (&VOP3_SDST_DPP8_3A, 9), (&VOP3_SDST_DPP16_3, 9)]).of("v_cmp_nge_f16").reads(&[EXEC]),
    op("v_cmp_nge_f32", "v.cmp.nge.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 25), (&VOP3_SDST_3B, 25)]).reads(&[EXEC]),
    op("v_cmp_nge_f32_dpp", "v.cmp.nge.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 25), (&VOPC_DPP8_3A, 25), (&VOPC_DPP16_3, 25)]).of("v_cmp_nge_f32").reads(&[EXEC]),
    op("v_cmp_nge_f32_e32", "v.cmp.nge.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 25)]).of("v_cmp_nge_f32").reads(&[EXEC]),
    op("v_cmp_nge_f32_e64", "v.cmp.nge.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 25)]).of("v_cmp_nge_f32").reads(&[EXEC]),
    op("v_cmp_nge_f32_e64_dpp", "v.cmp.nge.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 25), (&VOP3_SDST_DPP8_3E, 25), (&VOP3_SDST_DPP16_3B, 25)]).of("v_cmp_nge_f32").reads(&[EXEC]),
    op("v_cmp_nge_f64", "v.cmp.nge.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 41), (&VOP3_SDST_3B, 41)]).reads(&[EXEC]),
    op("v_cmp_nge_f64_e32", "v.cmp.nge.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 41)]).of("v_cmp_nge_f64").reads(&[EXEC]),
    op("v_cmp_nge_f64_e64", "v.cmp.nge.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 41)]).of("v_cmp_nge_f64").reads(&[EXEC]),
    op("v_cmp_ngt_f16", "v.cmp.ngt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 11), (&VOP3_SDST_3, 11)]).reads(&[EXEC]),
    op("v_cmp_ngt_f16_dpp", "v.cmp.ngt.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 11), (&VOPC_DPP8_3A, 11), (&VOPC_DPP16_3, 11)]).of("v_cmp_ngt_f16").reads(&[EXEC]),
    op("v_cmp_ngt_f16_e32", "v.cmp.ngt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 11)]).of("v_cmp_ngt_f16").reads(&[EXEC]),
    op("v_cmp_ngt_f16_e64", "v.cmp.ngt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 11)]).of("v_cmp_ngt_f16").reads(&[EXEC]),
    op("v_cmp_ngt_f16_e64_dpp", "v.cmp.ngt.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 11), (&VOP3_SDST_DPP8_3A, 11), (&VOP3_SDST_DPP16_3, 11)]).of("v_cmp_ngt_f16").reads(&[EXEC]),
    op("v_cmp_ngt_f32", "v.cmp.ngt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 27), (&VOP3_SDST_3B, 27)]).reads(&[EXEC]),
    op("v_cmp_ngt_f32_dpp", "v.cmp.ngt.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 27), (&VOPC_DPP8_3A, 27), (&VOPC_DPP16_3, 27)]).of("v_cmp_ngt_f32").reads(&[EXEC]),
    op("v_cmp_ngt_f32_e32", "v.cmp.ngt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 27)]).of("v_cmp_ngt_f32").reads(&[EXEC]),
    op("v_cmp_ngt_f32_e64", "v.cmp.ngt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 27)]).of("v_cmp_ngt_f32").reads(&[EXEC]),
    op("v_cmp_ngt_f32_e64_dpp", "v.cmp.ngt.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 27), (&VOP3_SDST_DPP8_3E, 27), (&VOP3_SDST_DPP16_3B, 27)]).of("v_cmp_ngt_f32").reads(&[EXEC]),
    op("v_cmp_ngt_f64", "v.cmp.ngt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 43), (&VOP3_SDST_3B, 43)]).reads(&[EXEC]),
    op("v_cmp_ngt_f64_e32", "v.cmp.ngt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 43)]).of("v_cmp_ngt_f64").reads(&[EXEC]),
    op("v_cmp_ngt_f64_e64", "v.cmp.ngt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 43)]).of("v_cmp_ngt_f64").reads(&[EXEC]),
    op("v_cmp_nle_f16", "v.cmp.nle.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 12), (&VOP3_SDST_3, 12)]).reads(&[EXEC]),
    op("v_cmp_nle_f16_dpp", "v.cmp.nle.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 12), (&VOPC_DPP8_3A, 12), (&VOPC_DPP16_3, 12)]).of("v_cmp_nle_f16").reads(&[EXEC]),
    op("v_cmp_nle_f16_e32", "v.cmp.nle.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 12)]).of("v_cmp_nle_f16").reads(&[EXEC]),
    op("v_cmp_nle_f16_e64", "v.cmp.nle.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 12)]).of("v_cmp_nle_f16").reads(&[EXEC]),
    op("v_cmp_nle_f16_e64_dpp", "v.cmp.nle.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 12), (&VOP3_SDST_DPP8_3A, 12), (&VOP3_SDST_DPP16_3, 12)]).of("v_cmp_nle_f16").reads(&[EXEC]),
    op("v_cmp_nle_f32", "v.cmp.nle.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 28), (&VOP3_SDST_3B, 28)]).reads(&[EXEC]),
    op("v_cmp_nle_f32_dpp", "v.cmp.nle.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 28), (&VOPC_DPP8_3A, 28), (&VOPC_DPP16_3, 28)]).of("v_cmp_nle_f32").reads(&[EXEC]),
    op("v_cmp_nle_f32_e32", "v.cmp.nle.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 28)]).of("v_cmp_nle_f32").reads(&[EXEC]),
    op("v_cmp_nle_f32_e64", "v.cmp.nle.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 28)]).of("v_cmp_nle_f32").reads(&[EXEC]),
    op("v_cmp_nle_f32_e64_dpp", "v.cmp.nle.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 28), (&VOP3_SDST_DPP8_3E, 28), (&VOP3_SDST_DPP16_3B, 28)]).of("v_cmp_nle_f32").reads(&[EXEC]),
    op("v_cmp_nle_f64", "v.cmp.nle.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 44), (&VOP3_SDST_3B, 44)]).reads(&[EXEC]),
    op("v_cmp_nle_f64_e32", "v.cmp.nle.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 44)]).of("v_cmp_nle_f64").reads(&[EXEC]),
    op("v_cmp_nle_f64_e64", "v.cmp.nle.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 44)]).of("v_cmp_nle_f64").reads(&[EXEC]),
    op("v_cmp_nlg_f16", "v.cmp.nlg.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 10), (&VOP3_SDST_3, 10)]).reads(&[EXEC]),
    op("v_cmp_nlg_f16_dpp", "v.cmp.nlg.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 10), (&VOPC_DPP8_3A, 10), (&VOPC_DPP16_3, 10)]).of("v_cmp_nlg_f16").reads(&[EXEC]),
    op("v_cmp_nlg_f16_e32", "v.cmp.nlg.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 10)]).of("v_cmp_nlg_f16").reads(&[EXEC]),
    op("v_cmp_nlg_f16_e64", "v.cmp.nlg.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 10)]).of("v_cmp_nlg_f16").reads(&[EXEC]),
    op("v_cmp_nlg_f16_e64_dpp", "v.cmp.nlg.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 10), (&VOP3_SDST_DPP8_3A, 10), (&VOP3_SDST_DPP16_3, 10)]).of("v_cmp_nlg_f16").reads(&[EXEC]),
    op("v_cmp_nlg_f32", "v.cmp.nlg.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 26), (&VOP3_SDST_3B, 26)]).reads(&[EXEC]),
    op("v_cmp_nlg_f32_dpp", "v.cmp.nlg.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 26), (&VOPC_DPP8_3A, 26), (&VOPC_DPP16_3, 26)]).of("v_cmp_nlg_f32").reads(&[EXEC]),
    op("v_cmp_nlg_f32_e32", "v.cmp.nlg.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 26)]).of("v_cmp_nlg_f32").reads(&[EXEC]),
    op("v_cmp_nlg_f32_e64", "v.cmp.nlg.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 26)]).of("v_cmp_nlg_f32").reads(&[EXEC]),
    op("v_cmp_nlg_f32_e64_dpp", "v.cmp.nlg.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 26), (&VOP3_SDST_DPP8_3E, 26), (&VOP3_SDST_DPP16_3B, 26)]).of("v_cmp_nlg_f32").reads(&[EXEC]),
    op("v_cmp_nlg_f64", "v.cmp.nlg.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 42), (&VOP3_SDST_3B, 42)]).reads(&[EXEC]),
    op("v_cmp_nlg_f64_e32", "v.cmp.nlg.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 42)]).of("v_cmp_nlg_f64").reads(&[EXEC]),
    op("v_cmp_nlg_f64_e64", "v.cmp.nlg.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 42)]).of("v_cmp_nlg_f64").reads(&[EXEC]),
    op("v_cmp_nlt_f16", "v.cmp.nlt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 14), (&VOP3_SDST_3, 14)]).reads(&[EXEC]),
    op("v_cmp_nlt_f16_dpp", "v.cmp.nlt.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 14), (&VOPC_DPP8_3A, 14), (&VOPC_DPP16_3, 14)]).of("v_cmp_nlt_f16").reads(&[EXEC]),
    op("v_cmp_nlt_f16_e32", "v.cmp.nlt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 14)]).of("v_cmp_nlt_f16").reads(&[EXEC]),
    op("v_cmp_nlt_f16_e64", "v.cmp.nlt.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 14)]).of("v_cmp_nlt_f16").reads(&[EXEC]),
    op("v_cmp_nlt_f16_e64_dpp", "v.cmp.nlt.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 14), (&VOP3_SDST_DPP8_3A, 14), (&VOP3_SDST_DPP16_3, 14)]).of("v_cmp_nlt_f16").reads(&[EXEC]),
    op("v_cmp_nlt_f32", "v.cmp.nlt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 30), (&VOP3_SDST_3B, 30)]).reads(&[EXEC]),
    op("v_cmp_nlt_f32_dpp", "v.cmp.nlt.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 30), (&VOPC_DPP8_3A, 30), (&VOPC_DPP16_3, 30)]).of("v_cmp_nlt_f32").reads(&[EXEC]),
    op("v_cmp_nlt_f32_e32", "v.cmp.nlt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 30)]).of("v_cmp_nlt_f32").reads(&[EXEC]),
    op("v_cmp_nlt_f32_e64", "v.cmp.nlt.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 30)]).of("v_cmp_nlt_f32").reads(&[EXEC]),
    op("v_cmp_nlt_f32_e64_dpp", "v.cmp.nlt.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 30), (&VOP3_SDST_DPP8_3E, 30), (&VOP3_SDST_DPP16_3B, 30)]).of("v_cmp_nlt_f32").reads(&[EXEC]),
    op("v_cmp_nlt_f64", "v.cmp.nlt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 46), (&VOP3_SDST_3B, 46)]).reads(&[EXEC]),
    op("v_cmp_nlt_f64_e32", "v.cmp.nlt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 46)]).of("v_cmp_nlt_f64").reads(&[EXEC]),
    op("v_cmp_nlt_f64_e64", "v.cmp.nlt.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 46)]).of("v_cmp_nlt_f64").reads(&[EXEC]),
    op("v_cmp_o_f16", "v.cmp.o.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 7), (&VOP3_SDST_3, 7)]).reads(&[EXEC]),
    op("v_cmp_o_f16_dpp", "v.cmp.o.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 7), (&VOPC_DPP8_3A, 7), (&VOPC_DPP16_3, 7)]).of("v_cmp_o_f16").reads(&[EXEC]),
    op("v_cmp_o_f16_e32", "v.cmp.o.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 7)]).of("v_cmp_o_f16").reads(&[EXEC]),
    op("v_cmp_o_f16_e64", "v.cmp.o.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 7)]).of("v_cmp_o_f16").reads(&[EXEC]),
    op("v_cmp_o_f16_e64_dpp", "v.cmp.o.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 7), (&VOP3_SDST_DPP8_3A, 7), (&VOP3_SDST_DPP16_3, 7)]).of("v_cmp_o_f16").reads(&[EXEC]),
    op("v_cmp_o_f32", "v.cmp.o.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 23), (&VOP3_SDST_3B, 23)]).reads(&[EXEC]),
    op("v_cmp_o_f32_dpp", "v.cmp.o.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 23), (&VOPC_DPP8_3A, 23), (&VOPC_DPP16_3, 23)]).of("v_cmp_o_f32").reads(&[EXEC]),
    op("v_cmp_o_f32_e32", "v.cmp.o.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 23)]).of("v_cmp_o_f32").reads(&[EXEC]),
    op("v_cmp_o_f32_e64", "v.cmp.o.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 23)]).of("v_cmp_o_f32").reads(&[EXEC]),
    op("v_cmp_o_f32_e64_dpp", "v.cmp.o.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 23), (&VOP3_SDST_DPP8_3E, 23), (&VOP3_SDST_DPP16_3B, 23)]).of("v_cmp_o_f32").reads(&[EXEC]),
    op("v_cmp_o_f64", "v.cmp.o.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 39), (&VOP3_SDST_3B, 39)]).reads(&[EXEC]),
    op("v_cmp_o_f64_e32", "v.cmp.o.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 39)]).of("v_cmp_o_f64").reads(&[EXEC]),
    op("v_cmp_o_f64_e64", "v.cmp.o.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 39)]).of("v_cmp_o_f64").reads(&[EXEC]),
    op("v_cmp_u_f16", "v.cmp.u.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 8), (&VOP3_SDST_3, 8)]).reads(&[EXEC]),
    op("v_cmp_u_f16_dpp", "v.cmp.u.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF16VNM_RF16VNM, &[(&VOPC_DPP8_3, 8), (&VOPC_DPP8_3A, 8), (&VOPC_DPP16_3, 8)]).of("v_cmp_u_f16").reads(&[EXEC]),
    op("v_cmp_u_f16_e32", "v.cmp.u.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOPC_3, 8)]).of("v_cmp_u_f16").reads(&[EXEC]),
    op("v_cmp_u_f16_e64", "v.cmp.u.f16", Valu, &[], WI32S_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_3, 8)]).of("v_cmp_u_f16").reads(&[EXEC]),
    op("v_cmp_u_f16_e64_dpp", "v.cmp.u.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_3, 8), (&VOP3_SDST_DPP8_3A, 8), (&VOP3_SDST_DPP16_3, 8)]).of("v_cmp_u_f16").reads(&[EXEC]),
    op("v_cmp_u_f32", "v.cmp.u.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 24), (&VOP3_SDST_3B, 24)]).reads(&[EXEC]),
    op("v_cmp_u_f32_dpp", "v.cmp.u.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32S_RF32VNM_RF32VNM, &[(&VOPC_DPP8_3, 24), (&VOPC_DPP8_3A, 24), (&VOPC_DPP16_3, 24)]).of("v_cmp_u_f32").reads(&[EXEC]),
    op("v_cmp_u_f32_e32", "v.cmp.u.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOPC_3, 24)]).of("v_cmp_u_f32").reads(&[EXEC]),
    op("v_cmp_u_f32_e64", "v.cmp.u.f32", Valu, &[], WI32S_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_3B, 24)]).of("v_cmp_u_f32").reads(&[EXEC]),
    op("v_cmp_u_f32_e64_dpp", "v.cmp.u.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32S_RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_3D, 24), (&VOP3_SDST_DPP8_3E, 24), (&VOP3_SDST_DPP16_3B, 24)]).of("v_cmp_u_f32").reads(&[EXEC]),
    op("v_cmp_u_f64", "v.cmp.u.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 40), (&VOP3_SDST_3B, 40)]).reads(&[EXEC]),
    op("v_cmp_u_f64_e32", "v.cmp.u.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOPC_3, 40)]).of("v_cmp_u_f64").reads(&[EXEC]),
    op("v_cmp_u_f64_e64", "v.cmp.u.f64", Valu, &[NoClause], WI32S_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_3B, 40)]).of("v_cmp_u_f64").reads(&[EXEC]),
    op("v_cmpx_class_f16", "v.cmpx.class.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RI16VSCKNM, &[(&VOPC_2, 253), (&VOP3_SDST_2, 253)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f16_dpp", "v.cmpx.class.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RI16VNM, &[(&VOPC_DPP8_2, 253), (&VOPC_DPP8_2A, 253), (&VOPC_DPP16_2, 253)]).of("v_cmpx_class_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f16_e32", "v.cmpx.class.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RI16VSCKNM, &[(&VOPC_2, 253)]).of("v_cmpx_class_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f16_e64", "v.cmpx.class.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RI16VSCKNM, &[(&VOP3_SDST_2, 253)]).of("v_cmpx_class_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f16_e64_dpp", "v.cmpx.class.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RI16VSCNM, &[(&VOP3_SDST_DPP8_2, 253), (&VOP3_SDST_DPP8_2A, 253), (&VOP3_SDST_DPP16_2, 253)]).of("v_cmpx_class_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f32", "v.cmpx.class.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RI32VSCK, &[(&VOPC_2, 254), (&VOP3_SDST_2A, 254)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f32_dpp", "v.cmpx.class.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RI32V, &[(&VOPC_DPP8_2, 254), (&VOPC_DPP8_2A, 254), (&VOPC_DPP16_2A, 254)]).of("v_cmpx_class_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f32_e32", "v.cmpx.class.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RI32VSCK, &[(&VOPC_2, 254)]).of("v_cmpx_class_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f32_e64", "v.cmpx.class.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RI32VSCK, &[(&VOP3_SDST_2A, 254)]).of("v_cmpx_class_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f32_e64_dpp", "v.cmpx.class.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RI32VSC, &[(&VOP3_SDST_DPP8_2B, 254), (&VOP3_SDST_DPP8_2C, 254), (&VOP3_SDST_DPP16_2A, 254)]).of("v_cmpx_class_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f64", "v.cmpx.class.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RI32VSCK, &[(&VOPC_2, 255), (&VOP3_SDST_2A, 255)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f64_e32", "v.cmpx.class.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RI32VSCK, &[(&VOPC_2, 255)]).of("v_cmpx_class_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_class_f64_e64", "v.cmpx.class.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RI32VSCK, &[(&VOP3_SDST_2A, 255)]).of("v_cmpx_class_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f16", "v.cmpx.eq.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 130), (&VOP3_SDST_2, 130)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f16_dpp", "v.cmpx.eq.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 130), (&VOPC_DPP8_2A, 130), (&VOPC_DPP16_2, 130)]).of("v_cmpx_eq_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f16_e32", "v.cmpx.eq.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 130)]).of("v_cmpx_eq_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f16_e64", "v.cmpx.eq.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 130)]).of("v_cmpx_eq_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f16_e64_dpp", "v.cmpx.eq.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 130), (&VOP3_SDST_DPP8_2A, 130), (&VOP3_SDST_DPP16_2, 130)]).of("v_cmpx_eq_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f32", "v.cmpx.eq.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 146), (&VOP3_SDST_2B, 146)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f32_dpp", "v.cmpx.eq.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 146), (&VOPC_DPP8_2A, 146), (&VOPC_DPP16_2, 146)]).of("v_cmpx_eq_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f32_e32", "v.cmpx.eq.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 146)]).of("v_cmpx_eq_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f32_e64", "v.cmpx.eq.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 146)]).of("v_cmpx_eq_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f32_e64_dpp", "v.cmpx.eq.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 146), (&VOP3_SDST_DPP8_2E, 146), (&VOP3_SDST_DPP16_2B, 146)]).of("v_cmpx_eq_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f64", "v.cmpx.eq.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 162), (&VOP3_SDST_2B, 162)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f64_e32", "v.cmpx.eq.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 162)]).of("v_cmpx_eq_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_f64_e64", "v.cmpx.eq.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 162)]).of("v_cmpx_eq_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i16", "v.cmpx.eq.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 178), (&VOP3_SDST_2C, 178)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i16_dpp", "v.cmpx.eq.i16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 178), (&VOPC_DPP8_2A, 178), (&VOPC_DPP16_2B, 178)]).of("v_cmpx_eq_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i16_e32", "v.cmpx.eq.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 178)]).of("v_cmpx_eq_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i16_e64", "v.cmpx.eq.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 178)]).of("v_cmpx_eq_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i16_e64_dpp", "v.cmpx.eq.i16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 178), (&VOP3_SDST_DPP8_2G, 178), (&VOP3_SDST_DPP16_2C, 178)]).of("v_cmpx_eq_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i32", "v.cmpx.eq.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 194), (&VOP3_SDST_2D, 194)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i32_dpp", "v.cmpx.eq.i32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 194), (&VOPC_DPP8_2A, 194), (&VOPC_DPP16_2B, 194)]).of("v_cmpx_eq_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i32_e32", "v.cmpx.eq.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 194)]).of("v_cmpx_eq_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i32_e64", "v.cmpx.eq.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 194)]).of("v_cmpx_eq_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i32_e64_dpp", "v.cmpx.eq.i32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 194), (&VOP3_SDST_DPP8_2I, 194), (&VOP3_SDST_DPP16_2D, 194)]).of("v_cmpx_eq_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i64", "v.cmpx.eq.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 210), (&VOP3_SDST_2D, 210)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i64_e32", "v.cmpx.eq.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 210)]).of("v_cmpx_eq_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_i64_e64", "v.cmpx.eq.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOP3_SDST_2D, 210)]).of("v_cmpx_eq_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u16", "v.cmpx.eq.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 186), (&VOP3_SDST_2C, 186)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u16_dpp", "v.cmpx.eq.u16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 186), (&VOPC_DPP8_2A, 186), (&VOPC_DPP16_2B, 186)]).of("v_cmpx_eq_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u16_e32", "v.cmpx.eq.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 186)]).of("v_cmpx_eq_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u16_e64", "v.cmpx.eq.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 186)]).of("v_cmpx_eq_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u16_e64_dpp", "v.cmpx.eq.u16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 186), (&VOP3_SDST_DPP8_2G, 186), (&VOP3_SDST_DPP16_2C, 186)]).of("v_cmpx_eq_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u32", "v.cmpx.eq.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 202), (&VOP3_SDST_2D, 202)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u32_dpp", "v.cmpx.eq.u32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 202), (&VOPC_DPP8_2A, 202), (&VOPC_DPP16_2B, 202)]).of("v_cmpx_eq_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u32_e32", "v.cmpx.eq.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 202)]).of("v_cmpx_eq_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u32_e64", "v.cmpx.eq.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 202)]).of("v_cmpx_eq_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u32_e64_dpp", "v.cmpx.eq.u32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 202), (&VOP3_SDST_DPP8_2I, 202), (&VOP3_SDST_DPP16_2D, 202)]).of("v_cmpx_eq_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u64", "v.cmpx.eq.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 218), (&VOP3_SDST_2D, 218)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u64_e32", "v.cmpx.eq.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 218)]).of("v_cmpx_eq_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_eq_u64_e64", "v.cmpx.eq.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOP3_SDST_2D, 218)]).of("v_cmpx_eq_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f16", "v.cmpx.ge.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 134), (&VOP3_SDST_2, 134)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f16_dpp", "v.cmpx.ge.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 134), (&VOPC_DPP8_2A, 134), (&VOPC_DPP16_2, 134)]).of("v_cmpx_ge_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f16_e32", "v.cmpx.ge.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 134)]).of("v_cmpx_ge_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f16_e64", "v.cmpx.ge.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 134)]).of("v_cmpx_ge_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f16_e64_dpp", "v.cmpx.ge.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 134), (&VOP3_SDST_DPP8_2A, 134), (&VOP3_SDST_DPP16_2, 134)]).of("v_cmpx_ge_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f32", "v.cmpx.ge.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 150), (&VOP3_SDST_2B, 150)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f32_dpp", "v.cmpx.ge.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 150), (&VOPC_DPP8_2A, 150), (&VOPC_DPP16_2, 150)]).of("v_cmpx_ge_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f32_e32", "v.cmpx.ge.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 150)]).of("v_cmpx_ge_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f32_e64", "v.cmpx.ge.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 150)]).of("v_cmpx_ge_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f32_e64_dpp", "v.cmpx.ge.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 150), (&VOP3_SDST_DPP8_2E, 150), (&VOP3_SDST_DPP16_2B, 150)]).of("v_cmpx_ge_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f64", "v.cmpx.ge.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 166), (&VOP3_SDST_2B, 166)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f64_e32", "v.cmpx.ge.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 166)]).of("v_cmpx_ge_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_f64_e64", "v.cmpx.ge.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 166)]).of("v_cmpx_ge_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i16", "v.cmpx.ge.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 182), (&VOP3_SDST_2C, 182)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i16_dpp", "v.cmpx.ge.i16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 182), (&VOPC_DPP8_2A, 182), (&VOPC_DPP16_2B, 182)]).of("v_cmpx_ge_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i16_e32", "v.cmpx.ge.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 182)]).of("v_cmpx_ge_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i16_e64", "v.cmpx.ge.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 182)]).of("v_cmpx_ge_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i16_e64_dpp", "v.cmpx.ge.i16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 182), (&VOP3_SDST_DPP8_2G, 182), (&VOP3_SDST_DPP16_2C, 182)]).of("v_cmpx_ge_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i32", "v.cmpx.ge.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 198), (&VOP3_SDST_2D, 198)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i32_dpp", "v.cmpx.ge.i32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 198), (&VOPC_DPP8_2A, 198), (&VOPC_DPP16_2B, 198)]).of("v_cmpx_ge_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i32_e32", "v.cmpx.ge.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 198)]).of("v_cmpx_ge_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i32_e64", "v.cmpx.ge.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 198)]).of("v_cmpx_ge_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i32_e64_dpp", "v.cmpx.ge.i32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 198), (&VOP3_SDST_DPP8_2I, 198), (&VOP3_SDST_DPP16_2D, 198)]).of("v_cmpx_ge_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i64", "v.cmpx.ge.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 214), (&VOP3_SDST_2D, 214)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i64_e32", "v.cmpx.ge.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 214)]).of("v_cmpx_ge_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_i64_e64", "v.cmpx.ge.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOP3_SDST_2D, 214)]).of("v_cmpx_ge_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u16", "v.cmpx.ge.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 190), (&VOP3_SDST_2C, 190)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u16_dpp", "v.cmpx.ge.u16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 190), (&VOPC_DPP8_2A, 190), (&VOPC_DPP16_2B, 190)]).of("v_cmpx_ge_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u16_e32", "v.cmpx.ge.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 190)]).of("v_cmpx_ge_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u16_e64", "v.cmpx.ge.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 190)]).of("v_cmpx_ge_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u16_e64_dpp", "v.cmpx.ge.u16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 190), (&VOP3_SDST_DPP8_2G, 190), (&VOP3_SDST_DPP16_2C, 190)]).of("v_cmpx_ge_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u32", "v.cmpx.ge.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 206), (&VOP3_SDST_2D, 206)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u32_dpp", "v.cmpx.ge.u32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 206), (&VOPC_DPP8_2A, 206), (&VOPC_DPP16_2B, 206)]).of("v_cmpx_ge_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u32_e32", "v.cmpx.ge.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 206)]).of("v_cmpx_ge_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u32_e64", "v.cmpx.ge.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 206)]).of("v_cmpx_ge_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u32_e64_dpp", "v.cmpx.ge.u32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 206), (&VOP3_SDST_DPP8_2I, 206), (&VOP3_SDST_DPP16_2D, 206)]).of("v_cmpx_ge_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u64", "v.cmpx.ge.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 222), (&VOP3_SDST_2D, 222)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u64_e32", "v.cmpx.ge.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 222)]).of("v_cmpx_ge_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ge_u64_e64", "v.cmpx.ge.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOP3_SDST_2D, 222)]).of("v_cmpx_ge_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f16", "v.cmpx.gt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 132), (&VOP3_SDST_2, 132)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f16_dpp", "v.cmpx.gt.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 132), (&VOPC_DPP8_2A, 132), (&VOPC_DPP16_2, 132)]).of("v_cmpx_gt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f16_e32", "v.cmpx.gt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 132)]).of("v_cmpx_gt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f16_e64", "v.cmpx.gt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 132)]).of("v_cmpx_gt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f16_e64_dpp", "v.cmpx.gt.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 132), (&VOP3_SDST_DPP8_2A, 132), (&VOP3_SDST_DPP16_2, 132)]).of("v_cmpx_gt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f32", "v.cmpx.gt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 148), (&VOP3_SDST_2B, 148)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f32_dpp", "v.cmpx.gt.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 148), (&VOPC_DPP8_2A, 148), (&VOPC_DPP16_2, 148)]).of("v_cmpx_gt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f32_e32", "v.cmpx.gt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 148)]).of("v_cmpx_gt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f32_e64", "v.cmpx.gt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 148)]).of("v_cmpx_gt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f32_e64_dpp", "v.cmpx.gt.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 148), (&VOP3_SDST_DPP8_2E, 148), (&VOP3_SDST_DPP16_2B, 148)]).of("v_cmpx_gt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f64", "v.cmpx.gt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 164), (&VOP3_SDST_2B, 164)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f64_e32", "v.cmpx.gt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 164)]).of("v_cmpx_gt_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_f64_e64", "v.cmpx.gt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 164)]).of("v_cmpx_gt_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i16", "v.cmpx.gt.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 180), (&VOP3_SDST_2C, 180)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i16_dpp", "v.cmpx.gt.i16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 180), (&VOPC_DPP8_2A, 180), (&VOPC_DPP16_2B, 180)]).of("v_cmpx_gt_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i16_e32", "v.cmpx.gt.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 180)]).of("v_cmpx_gt_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i16_e64", "v.cmpx.gt.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 180)]).of("v_cmpx_gt_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i16_e64_dpp", "v.cmpx.gt.i16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 180), (&VOP3_SDST_DPP8_2G, 180), (&VOP3_SDST_DPP16_2C, 180)]).of("v_cmpx_gt_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i32", "v.cmpx.gt.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 196), (&VOP3_SDST_2D, 196)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i32_dpp", "v.cmpx.gt.i32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 196), (&VOPC_DPP8_2A, 196), (&VOPC_DPP16_2B, 196)]).of("v_cmpx_gt_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i32_e32", "v.cmpx.gt.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 196)]).of("v_cmpx_gt_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i32_e64", "v.cmpx.gt.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 196)]).of("v_cmpx_gt_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i32_e64_dpp", "v.cmpx.gt.i32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 196), (&VOP3_SDST_DPP8_2I, 196), (&VOP3_SDST_DPP16_2D, 196)]).of("v_cmpx_gt_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i64", "v.cmpx.gt.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 212), (&VOP3_SDST_2D, 212)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i64_e32", "v.cmpx.gt.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 212)]).of("v_cmpx_gt_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_i64_e64", "v.cmpx.gt.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOP3_SDST_2D, 212)]).of("v_cmpx_gt_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u16", "v.cmpx.gt.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 188), (&VOP3_SDST_2C, 188)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u16_dpp", "v.cmpx.gt.u16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 188), (&VOPC_DPP8_2A, 188), (&VOPC_DPP16_2B, 188)]).of("v_cmpx_gt_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u16_e32", "v.cmpx.gt.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 188)]).of("v_cmpx_gt_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u16_e64", "v.cmpx.gt.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 188)]).of("v_cmpx_gt_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u16_e64_dpp", "v.cmpx.gt.u16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 188), (&VOP3_SDST_DPP8_2G, 188), (&VOP3_SDST_DPP16_2C, 188)]).of("v_cmpx_gt_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u32", "v.cmpx.gt.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 204), (&VOP3_SDST_2D, 204)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u32_dpp", "v.cmpx.gt.u32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 204), (&VOPC_DPP8_2A, 204), (&VOPC_DPP16_2B, 204)]).of("v_cmpx_gt_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u32_e32", "v.cmpx.gt.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 204)]).of("v_cmpx_gt_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u32_e64", "v.cmpx.gt.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 204)]).of("v_cmpx_gt_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u32_e64_dpp", "v.cmpx.gt.u32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 204), (&VOP3_SDST_DPP8_2I, 204), (&VOP3_SDST_DPP16_2D, 204)]).of("v_cmpx_gt_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u64", "v.cmpx.gt.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 220), (&VOP3_SDST_2D, 220)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u64_e32", "v.cmpx.gt.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 220)]).of("v_cmpx_gt_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_gt_u64_e64", "v.cmpx.gt.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOP3_SDST_2D, 220)]).of("v_cmpx_gt_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f16", "v.cmpx.le.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 131), (&VOP3_SDST_2, 131)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f16_dpp", "v.cmpx.le.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 131), (&VOPC_DPP8_2A, 131), (&VOPC_DPP16_2, 131)]).of("v_cmpx_le_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f16_e32", "v.cmpx.le.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 131)]).of("v_cmpx_le_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f16_e64", "v.cmpx.le.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 131)]).of("v_cmpx_le_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f16_e64_dpp", "v.cmpx.le.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 131), (&VOP3_SDST_DPP8_2A, 131), (&VOP3_SDST_DPP16_2, 131)]).of("v_cmpx_le_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f32", "v.cmpx.le.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 147), (&VOP3_SDST_2B, 147)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f32_dpp", "v.cmpx.le.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 147), (&VOPC_DPP8_2A, 147), (&VOPC_DPP16_2, 147)]).of("v_cmpx_le_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f32_e32", "v.cmpx.le.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 147)]).of("v_cmpx_le_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f32_e64", "v.cmpx.le.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 147)]).of("v_cmpx_le_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f32_e64_dpp", "v.cmpx.le.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 147), (&VOP3_SDST_DPP8_2E, 147), (&VOP3_SDST_DPP16_2B, 147)]).of("v_cmpx_le_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f64", "v.cmpx.le.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 163), (&VOP3_SDST_2B, 163)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f64_e32", "v.cmpx.le.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 163)]).of("v_cmpx_le_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_f64_e64", "v.cmpx.le.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 163)]).of("v_cmpx_le_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i16", "v.cmpx.le.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 179), (&VOP3_SDST_2C, 179)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i16_dpp", "v.cmpx.le.i16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 179), (&VOPC_DPP8_2A, 179), (&VOPC_DPP16_2B, 179)]).of("v_cmpx_le_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i16_e32", "v.cmpx.le.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 179)]).of("v_cmpx_le_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i16_e64", "v.cmpx.le.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 179)]).of("v_cmpx_le_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i16_e64_dpp", "v.cmpx.le.i16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 179), (&VOP3_SDST_DPP8_2G, 179), (&VOP3_SDST_DPP16_2C, 179)]).of("v_cmpx_le_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i32", "v.cmpx.le.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 195), (&VOP3_SDST_2D, 195)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i32_dpp", "v.cmpx.le.i32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 195), (&VOPC_DPP8_2A, 195), (&VOPC_DPP16_2B, 195)]).of("v_cmpx_le_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i32_e32", "v.cmpx.le.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 195)]).of("v_cmpx_le_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i32_e64", "v.cmpx.le.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 195)]).of("v_cmpx_le_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i32_e64_dpp", "v.cmpx.le.i32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 195), (&VOP3_SDST_DPP8_2I, 195), (&VOP3_SDST_DPP16_2D, 195)]).of("v_cmpx_le_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i64", "v.cmpx.le.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 211), (&VOP3_SDST_2D, 211)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i64_e32", "v.cmpx.le.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 211)]).of("v_cmpx_le_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_i64_e64", "v.cmpx.le.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOP3_SDST_2D, 211)]).of("v_cmpx_le_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u16", "v.cmpx.le.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 187), (&VOP3_SDST_2C, 187)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u16_dpp", "v.cmpx.le.u16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 187), (&VOPC_DPP8_2A, 187), (&VOPC_DPP16_2B, 187)]).of("v_cmpx_le_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u16_e32", "v.cmpx.le.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 187)]).of("v_cmpx_le_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u16_e64", "v.cmpx.le.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 187)]).of("v_cmpx_le_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u16_e64_dpp", "v.cmpx.le.u16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 187), (&VOP3_SDST_DPP8_2G, 187), (&VOP3_SDST_DPP16_2C, 187)]).of("v_cmpx_le_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u32", "v.cmpx.le.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 203), (&VOP3_SDST_2D, 203)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u32_dpp", "v.cmpx.le.u32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 203), (&VOPC_DPP8_2A, 203), (&VOPC_DPP16_2B, 203)]).of("v_cmpx_le_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u32_e32", "v.cmpx.le.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 203)]).of("v_cmpx_le_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u32_e64", "v.cmpx.le.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 203)]).of("v_cmpx_le_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u32_e64_dpp", "v.cmpx.le.u32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 203), (&VOP3_SDST_DPP8_2I, 203), (&VOP3_SDST_DPP16_2D, 203)]).of("v_cmpx_le_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u64", "v.cmpx.le.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 219), (&VOP3_SDST_2D, 219)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u64_e32", "v.cmpx.le.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 219)]).of("v_cmpx_le_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_le_u64_e64", "v.cmpx.le.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOP3_SDST_2D, 219)]).of("v_cmpx_le_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f16", "v.cmpx.lg.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 133), (&VOP3_SDST_2, 133)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f16_dpp", "v.cmpx.lg.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 133), (&VOPC_DPP8_2A, 133), (&VOPC_DPP16_2, 133)]).of("v_cmpx_lg_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f16_e32", "v.cmpx.lg.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 133)]).of("v_cmpx_lg_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f16_e64", "v.cmpx.lg.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 133)]).of("v_cmpx_lg_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f16_e64_dpp", "v.cmpx.lg.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 133), (&VOP3_SDST_DPP8_2A, 133), (&VOP3_SDST_DPP16_2, 133)]).of("v_cmpx_lg_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f32", "v.cmpx.lg.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 149), (&VOP3_SDST_2B, 149)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f32_dpp", "v.cmpx.lg.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 149), (&VOPC_DPP8_2A, 149), (&VOPC_DPP16_2, 149)]).of("v_cmpx_lg_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f32_e32", "v.cmpx.lg.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 149)]).of("v_cmpx_lg_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f32_e64", "v.cmpx.lg.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 149)]).of("v_cmpx_lg_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f32_e64_dpp", "v.cmpx.lg.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 149), (&VOP3_SDST_DPP8_2E, 149), (&VOP3_SDST_DPP16_2B, 149)]).of("v_cmpx_lg_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f64", "v.cmpx.lg.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 165), (&VOP3_SDST_2B, 165)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f64_e32", "v.cmpx.lg.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 165)]).of("v_cmpx_lg_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lg_f64_e64", "v.cmpx.lg.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 165)]).of("v_cmpx_lg_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f16", "v.cmpx.lt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 129), (&VOP3_SDST_2, 129)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f16_dpp", "v.cmpx.lt.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 129), (&VOPC_DPP8_2A, 129), (&VOPC_DPP16_2, 129)]).of("v_cmpx_lt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f16_e32", "v.cmpx.lt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 129)]).of("v_cmpx_lt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f16_e64", "v.cmpx.lt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 129)]).of("v_cmpx_lt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f16_e64_dpp", "v.cmpx.lt.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 129), (&VOP3_SDST_DPP8_2A, 129), (&VOP3_SDST_DPP16_2, 129)]).of("v_cmpx_lt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f32", "v.cmpx.lt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 145), (&VOP3_SDST_2B, 145)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f32_dpp", "v.cmpx.lt.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 145), (&VOPC_DPP8_2A, 145), (&VOPC_DPP16_2, 145)]).of("v_cmpx_lt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f32_e32", "v.cmpx.lt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 145)]).of("v_cmpx_lt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f32_e64", "v.cmpx.lt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 145)]).of("v_cmpx_lt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f32_e64_dpp", "v.cmpx.lt.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 145), (&VOP3_SDST_DPP8_2E, 145), (&VOP3_SDST_DPP16_2B, 145)]).of("v_cmpx_lt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f64", "v.cmpx.lt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 161), (&VOP3_SDST_2B, 161)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f64_e32", "v.cmpx.lt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 161)]).of("v_cmpx_lt_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_f64_e64", "v.cmpx.lt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 161)]).of("v_cmpx_lt_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i16", "v.cmpx.lt.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 177), (&VOP3_SDST_2C, 177)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i16_dpp", "v.cmpx.lt.i16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 177), (&VOPC_DPP8_2A, 177), (&VOPC_DPP16_2B, 177)]).of("v_cmpx_lt_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i16_e32", "v.cmpx.lt.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 177)]).of("v_cmpx_lt_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i16_e64", "v.cmpx.lt.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 177)]).of("v_cmpx_lt_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i16_e64_dpp", "v.cmpx.lt.i16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 177), (&VOP3_SDST_DPP8_2G, 177), (&VOP3_SDST_DPP16_2C, 177)]).of("v_cmpx_lt_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i32", "v.cmpx.lt.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 193), (&VOP3_SDST_2D, 193)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i32_dpp", "v.cmpx.lt.i32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 193), (&VOPC_DPP8_2A, 193), (&VOPC_DPP16_2B, 193)]).of("v_cmpx_lt_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i32_e32", "v.cmpx.lt.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 193)]).of("v_cmpx_lt_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i32_e64", "v.cmpx.lt.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 193)]).of("v_cmpx_lt_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i32_e64_dpp", "v.cmpx.lt.i32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 193), (&VOP3_SDST_DPP8_2I, 193), (&VOP3_SDST_DPP16_2D, 193)]).of("v_cmpx_lt_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i64", "v.cmpx.lt.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 209), (&VOP3_SDST_2D, 209)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i64_e32", "v.cmpx.lt.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 209)]).of("v_cmpx_lt_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_i64_e64", "v.cmpx.lt.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOP3_SDST_2D, 209)]).of("v_cmpx_lt_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u16", "v.cmpx.lt.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 185), (&VOP3_SDST_2C, 185)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u16_dpp", "v.cmpx.lt.u16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 185), (&VOPC_DPP8_2A, 185), (&VOPC_DPP16_2B, 185)]).of("v_cmpx_lt_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u16_e32", "v.cmpx.lt.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 185)]).of("v_cmpx_lt_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u16_e64", "v.cmpx.lt.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 185)]).of("v_cmpx_lt_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u16_e64_dpp", "v.cmpx.lt.u16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 185), (&VOP3_SDST_DPP8_2G, 185), (&VOP3_SDST_DPP16_2C, 185)]).of("v_cmpx_lt_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u32", "v.cmpx.lt.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 201), (&VOP3_SDST_2D, 201)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u32_dpp", "v.cmpx.lt.u32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 201), (&VOPC_DPP8_2A, 201), (&VOPC_DPP16_2B, 201)]).of("v_cmpx_lt_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u32_e32", "v.cmpx.lt.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 201)]).of("v_cmpx_lt_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u32_e64", "v.cmpx.lt.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 201)]).of("v_cmpx_lt_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u32_e64_dpp", "v.cmpx.lt.u32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 201), (&VOP3_SDST_DPP8_2I, 201), (&VOP3_SDST_DPP16_2D, 201)]).of("v_cmpx_lt_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u64", "v.cmpx.lt.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 217), (&VOP3_SDST_2D, 217)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u64_e32", "v.cmpx.lt.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 217)]).of("v_cmpx_lt_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_lt_u64_e64", "v.cmpx.lt.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOP3_SDST_2D, 217)]).of("v_cmpx_lt_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i16", "v.cmpx.ne.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 181), (&VOP3_SDST_2C, 181)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i16_dpp", "v.cmpx.ne.i16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 181), (&VOPC_DPP8_2A, 181), (&VOPC_DPP16_2B, 181)]).of("v_cmpx_ne_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i16_e32", "v.cmpx.ne.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 181)]).of("v_cmpx_ne_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i16_e64", "v.cmpx.ne.i16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 181)]).of("v_cmpx_ne_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i16_e64_dpp", "v.cmpx.ne.i16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 181), (&VOP3_SDST_DPP8_2G, 181), (&VOP3_SDST_DPP16_2C, 181)]).of("v_cmpx_ne_i16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i32", "v.cmpx.ne.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 197), (&VOP3_SDST_2D, 197)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i32_dpp", "v.cmpx.ne.i32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 197), (&VOPC_DPP8_2A, 197), (&VOPC_DPP16_2B, 197)]).of("v_cmpx_ne_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i32_e32", "v.cmpx.ne.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 197)]).of("v_cmpx_ne_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i32_e64", "v.cmpx.ne.i32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 197)]).of("v_cmpx_ne_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i32_e64_dpp", "v.cmpx.ne.i32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 197), (&VOP3_SDST_DPP8_2I, 197), (&VOP3_SDST_DPP16_2D, 197)]).of("v_cmpx_ne_i32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i64", "v.cmpx.ne.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 213), (&VOP3_SDST_2D, 213)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i64_e32", "v.cmpx.ne.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOPC_2, 213)]).of("v_cmpx_ne_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_i64_e64", "v.cmpx.ne.i64", Valu, &[WritesExec, Cmpx], RS64VSCK_RS64VSCK, &[(&VOP3_SDST_2D, 213)]).of("v_cmpx_ne_i64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u16", "v.cmpx.ne.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 189), (&VOP3_SDST_2C, 189)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u16_dpp", "v.cmpx.ne.u16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16V, &[(&VOPC_DPP8_2, 189), (&VOPC_DPP8_2A, 189), (&VOPC_DPP16_2B, 189)]).of("v_cmpx_ne_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u16_e32", "v.cmpx.ne.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOPC_2, 189)]).of("v_cmpx_ne_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u16_e64", "v.cmpx.ne.u16", Valu, &[WritesExec, Cmpx], RI16VSCK_RI16VSCK, &[(&VOP3_SDST_2C, 189)]).of("v_cmpx_ne_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u16_e64_dpp", "v.cmpx.ne.u16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI16V_RI16VSC, &[(&VOP3_SDST_DPP8_2F, 189), (&VOP3_SDST_DPP8_2G, 189), (&VOP3_SDST_DPP16_2C, 189)]).of("v_cmpx_ne_u16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u32", "v.cmpx.ne.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 205), (&VOP3_SDST_2D, 205)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u32_dpp", "v.cmpx.ne.u32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32V, &[(&VOPC_DPP8_2, 205), (&VOPC_DPP8_2A, 205), (&VOPC_DPP16_2B, 205)]).of("v_cmpx_ne_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u32_e32", "v.cmpx.ne.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOPC_2, 205)]).of("v_cmpx_ne_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u32_e64", "v.cmpx.ne.u32", Valu, &[WritesExec, Cmpx], RI32VSCK_RI32VSCK, &[(&VOP3_SDST_2D, 205)]).of("v_cmpx_ne_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u32_e64_dpp", "v.cmpx.ne.u32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RI32V_RI32VSC, &[(&VOP3_SDST_DPP8_2H, 205), (&VOP3_SDST_DPP8_2I, 205), (&VOP3_SDST_DPP16_2D, 205)]).of("v_cmpx_ne_u32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u64", "v.cmpx.ne.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 221), (&VOP3_SDST_2D, 221)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u64_e32", "v.cmpx.ne.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOPC_2, 221)]).of("v_cmpx_ne_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ne_u64_e64", "v.cmpx.ne.u64", Valu, &[WritesExec, Cmpx], RI64VSCK_RI64VSCK, &[(&VOP3_SDST_2D, 221)]).of("v_cmpx_ne_u64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f16", "v.cmpx.neq.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 141), (&VOP3_SDST_2, 141)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f16_dpp", "v.cmpx.neq.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 141), (&VOPC_DPP8_2A, 141), (&VOPC_DPP16_2, 141)]).of("v_cmpx_neq_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f16_e32", "v.cmpx.neq.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 141)]).of("v_cmpx_neq_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f16_e64", "v.cmpx.neq.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 141)]).of("v_cmpx_neq_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f16_e64_dpp", "v.cmpx.neq.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 141), (&VOP3_SDST_DPP8_2A, 141), (&VOP3_SDST_DPP16_2, 141)]).of("v_cmpx_neq_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f32", "v.cmpx.neq.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 157), (&VOP3_SDST_2B, 157)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f32_dpp", "v.cmpx.neq.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 157), (&VOPC_DPP8_2A, 157), (&VOPC_DPP16_2, 157)]).of("v_cmpx_neq_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f32_e32", "v.cmpx.neq.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 157)]).of("v_cmpx_neq_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f32_e64", "v.cmpx.neq.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 157)]).of("v_cmpx_neq_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f32_e64_dpp", "v.cmpx.neq.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 157), (&VOP3_SDST_DPP8_2E, 157), (&VOP3_SDST_DPP16_2B, 157)]).of("v_cmpx_neq_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f64", "v.cmpx.neq.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 173), (&VOP3_SDST_2B, 173)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f64_e32", "v.cmpx.neq.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 173)]).of("v_cmpx_neq_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_neq_f64_e64", "v.cmpx.neq.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 173)]).of("v_cmpx_neq_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f16", "v.cmpx.nge.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 137), (&VOP3_SDST_2, 137)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f16_dpp", "v.cmpx.nge.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 137), (&VOPC_DPP8_2A, 137), (&VOPC_DPP16_2, 137)]).of("v_cmpx_nge_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f16_e32", "v.cmpx.nge.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 137)]).of("v_cmpx_nge_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f16_e64", "v.cmpx.nge.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 137)]).of("v_cmpx_nge_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f16_e64_dpp", "v.cmpx.nge.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 137), (&VOP3_SDST_DPP8_2A, 137), (&VOP3_SDST_DPP16_2, 137)]).of("v_cmpx_nge_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f32", "v.cmpx.nge.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 153), (&VOP3_SDST_2B, 153)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f32_dpp", "v.cmpx.nge.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 153), (&VOPC_DPP8_2A, 153), (&VOPC_DPP16_2, 153)]).of("v_cmpx_nge_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f32_e32", "v.cmpx.nge.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 153)]).of("v_cmpx_nge_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f32_e64", "v.cmpx.nge.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 153)]).of("v_cmpx_nge_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f32_e64_dpp", "v.cmpx.nge.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 153), (&VOP3_SDST_DPP8_2E, 153), (&VOP3_SDST_DPP16_2B, 153)]).of("v_cmpx_nge_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f64", "v.cmpx.nge.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 169), (&VOP3_SDST_2B, 169)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f64_e32", "v.cmpx.nge.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 169)]).of("v_cmpx_nge_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nge_f64_e64", "v.cmpx.nge.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 169)]).of("v_cmpx_nge_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f16", "v.cmpx.ngt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 139), (&VOP3_SDST_2, 139)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f16_dpp", "v.cmpx.ngt.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 139), (&VOPC_DPP8_2A, 139), (&VOPC_DPP16_2, 139)]).of("v_cmpx_ngt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f16_e32", "v.cmpx.ngt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 139)]).of("v_cmpx_ngt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f16_e64", "v.cmpx.ngt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 139)]).of("v_cmpx_ngt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f16_e64_dpp", "v.cmpx.ngt.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 139), (&VOP3_SDST_DPP8_2A, 139), (&VOP3_SDST_DPP16_2, 139)]).of("v_cmpx_ngt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f32", "v.cmpx.ngt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 155), (&VOP3_SDST_2B, 155)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f32_dpp", "v.cmpx.ngt.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 155), (&VOPC_DPP8_2A, 155), (&VOPC_DPP16_2, 155)]).of("v_cmpx_ngt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f32_e32", "v.cmpx.ngt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 155)]).of("v_cmpx_ngt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f32_e64", "v.cmpx.ngt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 155)]).of("v_cmpx_ngt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f32_e64_dpp", "v.cmpx.ngt.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 155), (&VOP3_SDST_DPP8_2E, 155), (&VOP3_SDST_DPP16_2B, 155)]).of("v_cmpx_ngt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f64", "v.cmpx.ngt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 171), (&VOP3_SDST_2B, 171)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f64_e32", "v.cmpx.ngt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 171)]).of("v_cmpx_ngt_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_ngt_f64_e64", "v.cmpx.ngt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 171)]).of("v_cmpx_ngt_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f16", "v.cmpx.nle.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 140), (&VOP3_SDST_2, 140)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f16_dpp", "v.cmpx.nle.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 140), (&VOPC_DPP8_2A, 140), (&VOPC_DPP16_2, 140)]).of("v_cmpx_nle_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f16_e32", "v.cmpx.nle.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 140)]).of("v_cmpx_nle_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f16_e64", "v.cmpx.nle.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 140)]).of("v_cmpx_nle_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f16_e64_dpp", "v.cmpx.nle.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 140), (&VOP3_SDST_DPP8_2A, 140), (&VOP3_SDST_DPP16_2, 140)]).of("v_cmpx_nle_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f32", "v.cmpx.nle.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 156), (&VOP3_SDST_2B, 156)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f32_dpp", "v.cmpx.nle.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 156), (&VOPC_DPP8_2A, 156), (&VOPC_DPP16_2, 156)]).of("v_cmpx_nle_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f32_e32", "v.cmpx.nle.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 156)]).of("v_cmpx_nle_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f32_e64", "v.cmpx.nle.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 156)]).of("v_cmpx_nle_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f32_e64_dpp", "v.cmpx.nle.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 156), (&VOP3_SDST_DPP8_2E, 156), (&VOP3_SDST_DPP16_2B, 156)]).of("v_cmpx_nle_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f64", "v.cmpx.nle.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 172), (&VOP3_SDST_2B, 172)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f64_e32", "v.cmpx.nle.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 172)]).of("v_cmpx_nle_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nle_f64_e64", "v.cmpx.nle.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 172)]).of("v_cmpx_nle_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f16", "v.cmpx.nlg.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 138), (&VOP3_SDST_2, 138)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f16_dpp", "v.cmpx.nlg.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 138), (&VOPC_DPP8_2A, 138), (&VOPC_DPP16_2, 138)]).of("v_cmpx_nlg_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f16_e32", "v.cmpx.nlg.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 138)]).of("v_cmpx_nlg_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f16_e64", "v.cmpx.nlg.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 138)]).of("v_cmpx_nlg_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f16_e64_dpp", "v.cmpx.nlg.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 138), (&VOP3_SDST_DPP8_2A, 138), (&VOP3_SDST_DPP16_2, 138)]).of("v_cmpx_nlg_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f32", "v.cmpx.nlg.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 154), (&VOP3_SDST_2B, 154)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f32_dpp", "v.cmpx.nlg.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 154), (&VOPC_DPP8_2A, 154), (&VOPC_DPP16_2, 154)]).of("v_cmpx_nlg_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f32_e32", "v.cmpx.nlg.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 154)]).of("v_cmpx_nlg_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f32_e64", "v.cmpx.nlg.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 154)]).of("v_cmpx_nlg_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f32_e64_dpp", "v.cmpx.nlg.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 154), (&VOP3_SDST_DPP8_2E, 154), (&VOP3_SDST_DPP16_2B, 154)]).of("v_cmpx_nlg_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f64", "v.cmpx.nlg.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 170), (&VOP3_SDST_2B, 170)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f64_e32", "v.cmpx.nlg.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 170)]).of("v_cmpx_nlg_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlg_f64_e64", "v.cmpx.nlg.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 170)]).of("v_cmpx_nlg_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f16", "v.cmpx.nlt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 142), (&VOP3_SDST_2, 142)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f16_dpp", "v.cmpx.nlt.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 142), (&VOPC_DPP8_2A, 142), (&VOPC_DPP16_2, 142)]).of("v_cmpx_nlt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f16_e32", "v.cmpx.nlt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 142)]).of("v_cmpx_nlt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f16_e64", "v.cmpx.nlt.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 142)]).of("v_cmpx_nlt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f16_e64_dpp", "v.cmpx.nlt.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 142), (&VOP3_SDST_DPP8_2A, 142), (&VOP3_SDST_DPP16_2, 142)]).of("v_cmpx_nlt_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f32", "v.cmpx.nlt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 158), (&VOP3_SDST_2B, 158)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f32_dpp", "v.cmpx.nlt.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 158), (&VOPC_DPP8_2A, 158), (&VOPC_DPP16_2, 158)]).of("v_cmpx_nlt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f32_e32", "v.cmpx.nlt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 158)]).of("v_cmpx_nlt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f32_e64", "v.cmpx.nlt.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 158)]).of("v_cmpx_nlt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f32_e64_dpp", "v.cmpx.nlt.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 158), (&VOP3_SDST_DPP8_2E, 158), (&VOP3_SDST_DPP16_2B, 158)]).of("v_cmpx_nlt_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f64", "v.cmpx.nlt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 174), (&VOP3_SDST_2B, 174)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f64_e32", "v.cmpx.nlt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 174)]).of("v_cmpx_nlt_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_nlt_f64_e64", "v.cmpx.nlt.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 174)]).of("v_cmpx_nlt_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f16", "v.cmpx.o.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 135), (&VOP3_SDST_2, 135)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f16_dpp", "v.cmpx.o.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 135), (&VOPC_DPP8_2A, 135), (&VOPC_DPP16_2, 135)]).of("v_cmpx_o_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f16_e32", "v.cmpx.o.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 135)]).of("v_cmpx_o_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f16_e64", "v.cmpx.o.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 135)]).of("v_cmpx_o_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f16_e64_dpp", "v.cmpx.o.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 135), (&VOP3_SDST_DPP8_2A, 135), (&VOP3_SDST_DPP16_2, 135)]).of("v_cmpx_o_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f32", "v.cmpx.o.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 151), (&VOP3_SDST_2B, 151)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f32_dpp", "v.cmpx.o.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 151), (&VOPC_DPP8_2A, 151), (&VOPC_DPP16_2, 151)]).of("v_cmpx_o_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f32_e32", "v.cmpx.o.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 151)]).of("v_cmpx_o_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f32_e64", "v.cmpx.o.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 151)]).of("v_cmpx_o_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f32_e64_dpp", "v.cmpx.o.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 151), (&VOP3_SDST_DPP8_2E, 151), (&VOP3_SDST_DPP16_2B, 151)]).of("v_cmpx_o_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f64", "v.cmpx.o.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 167), (&VOP3_SDST_2B, 167)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f64_e32", "v.cmpx.o.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 167)]).of("v_cmpx_o_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_o_f64_e64", "v.cmpx.o.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 167)]).of("v_cmpx_o_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f16", "v.cmpx.u.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 136), (&VOP3_SDST_2, 136)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f16_dpp", "v.cmpx.u.f16.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VNM, &[(&VOPC_DPP8_2, 136), (&VOPC_DPP8_2A, 136), (&VOPC_DPP16_2, 136)]).of("v_cmpx_u_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f16_e32", "v.cmpx.u.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOPC_2, 136)]).of("v_cmpx_u_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f16_e64", "v.cmpx.u.f16", Valu, &[WritesExec, Cmpx], RF16VSCKNM_RF16VSCKNM, &[(&VOP3_SDST_2, 136)]).of("v_cmpx_u_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f16_e64_dpp", "v.cmpx.u.f16.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF16VNM_RF16VSCNM, &[(&VOP3_SDST_DPP8_2, 136), (&VOP3_SDST_DPP8_2A, 136), (&VOP3_SDST_DPP16_2, 136)]).of("v_cmpx_u_f16").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f32", "v.cmpx.u.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 152), (&VOP3_SDST_2B, 152)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f32_dpp", "v.cmpx.u.f32.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VNM, &[(&VOPC_DPP8_2, 152), (&VOPC_DPP8_2A, 152), (&VOPC_DPP16_2, 152)]).of("v_cmpx_u_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f32_e32", "v.cmpx.u.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOPC_2, 152)]).of("v_cmpx_u_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f32_e64", "v.cmpx.u.f32", Valu, &[WritesExec, Cmpx], RF32VSCKNM_RF32VSCKNM, &[(&VOP3_SDST_2B, 152)]).of("v_cmpx_u_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f32_e64_dpp", "v.cmpx.u.f32.e64.dpp", Valu, &[CrossLane, Partial, WritesExec, Cmpx, Dpp], RF32VNM_RF32VSCNM, &[(&VOP3_SDST_DPP8_2D, 152), (&VOP3_SDST_DPP8_2E, 152), (&VOP3_SDST_DPP16_2B, 152)]).of("v_cmpx_u_f32").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f64", "v.cmpx.u.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 168), (&VOP3_SDST_2B, 168)]).reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f64_e32", "v.cmpx.u.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOPC_2, 168)]).of("v_cmpx_u_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cmpx_u_f64_e64", "v.cmpx.u.f64", Valu, &[NoClause, WritesExec, Cmpx], RF64VSCKNM_RF64VSCKNM, &[(&VOP3_SDST_2B, 168)]).of("v_cmpx_u_f64").reads(&[EXEC]).writes(&[EXEC]),
    op("v_cndmask_b16", "v.cndmask.b16", Valu, &[Partial], WI16V_RI16VSCKNM_RI16VSCKNM_RI32S, &[(&VOP3_4B, 605)]).reads(&[EXEC]),
    op("v_cndmask_b16_e64_dpp", "v.cndmask.b16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC_RI32S, &[(&VOP3_DPP8_4D, 605), (&VOP3_DPP8_4E, 605), (&VOP3_DPP16_4B, 605)]).of("v_cndmask_b16").reads(&[EXEC]),
    op("v_cndmask_b32", "v.cndmask.b32", Valu, &[MaskOfM0], WI32V_RI32VSCKNM_RI32VSCKNM_RI32S, &[(&VOP2_4, 1), (&VOP3_4C, 257)]).calc(Pick, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cndmask_b32_dpp", "v.cndmask.b32.dpp", Valu, &[CrossLane, Partial, Dpp, MaskOfM0], WI32V_RI32VNM_RI32VNM_RI32S, &[(&VOP2_DPP8_4, 1), (&VOP2_DPP8_4A, 1), (&VOP2_DPP16_4, 1)]).of("v_cndmask_b32").reads(&[EXEC]),
    op("v_cndmask_b32_e32", "v.cndmask.b32", Valu, &[MaskOfM0], WI32V_RI32VSCKNM_RI32VSCKNM_RI32S, &[(&VOP2_4, 1)]).of("v_cndmask_b32").calc(Pick, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cndmask_b32_e64", "v.cndmask.b32", Valu, &[MaskOfM0], WI32V_RI32VSCKNM_RI32VSCKNM_RI32S, &[(&VOP3_4C, 257)]).of("v_cndmask_b32").calc(Pick, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_cndmask_b32_e64_dpp", "v.cndmask.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp, MaskOfM0], WI32V_RI32VNM_RI32VSCNM_RI32S, &[(&VOP3_DPP8_4T, 257), (&VOP3_DPP8_4U, 257), (&VOP3_DPP16_4J, 257)]).of("v_cndmask_b32").reads(&[EXEC]),
    op("v_cos_f16", "v.cos.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 97), (&VOP3_2A, 481)]).reads(&[EXEC]),
    op("v_cos_f16_dpp", "v.cos.f16.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 97), (&VOP1_DPP8_2A, 97), (&VOP1_DPP16_2A, 97)]).of("v_cos_f16").reads(&[EXEC]),
    op("v_cos_f16_e32", "v.cos.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 97)]).of("v_cos_f16").reads(&[EXEC]),
    op("v_cos_f16_e64", "v.cos.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 481)]).of("v_cos_f16").reads(&[EXEC]),
    op("v_cos_f16_e64_dpp", "v.cos.f16.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 481), (&VOP3_DPP8_2C, 481), (&VOP3_DPP16_2A, 481)]).of("v_cos_f16").reads(&[EXEC]),
    op("v_cos_f32", "v.cos.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 54), (&VOP3_2B, 438)]).reads(&[EXEC]),
    op("v_cos_f32_dpp", "v.cos.f32.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 54), (&VOP1_DPP8_2A, 54), (&VOP1_DPP16_2A, 54)]).of("v_cos_f32").reads(&[EXEC]),
    op("v_cos_f32_e32", "v.cos.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 54)]).of("v_cos_f32").reads(&[EXEC]),
    op("v_cos_f32_e64", "v.cos.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP3_2B, 438)]).of("v_cos_f32").reads(&[EXEC]),
    op("v_cos_f32_e64_dpp", "v.cos.f32.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 438), (&VOP3_DPP8_2E, 438), (&VOP3_DPP16_2B, 438)]).of("v_cos_f32").reads(&[EXEC]),
    op("v_ctz_i32_b32", "v.ctz.i32.b32", Valu, &[], WI32V_RI32VSCK, &[(&VOP1_2, 58), (&VOP3_2, 442)]).reads(&[EXEC]),
    op("v_ctz_i32_b32_dpp", "v.ctz.i32.b32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP1_DPP8_2, 58), (&VOP1_DPP8_2A, 58), (&VOP1_DPP16_2, 58)]).of("v_ctz_i32_b32").reads(&[EXEC]),
    op("v_ctz_i32_b32_e32", "v.ctz.i32.b32", Valu, &[], WI32V_RI32VSCK, &[(&VOP1_2, 58)]).of("v_ctz_i32_b32").reads(&[EXEC]),
    op("v_ctz_i32_b32_e64", "v.ctz.i32.b32", Valu, &[], WI32V_RI32VSCK, &[(&VOP3_2, 442)]).of("v_ctz_i32_b32").reads(&[EXEC]),
    op("v_ctz_i32_b32_e64_dpp", "v.ctz.i32.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP3_DPP8_2, 442), (&VOP3_DPP8_2A, 442), (&VOP3_DPP16_2, 442)]).of("v_ctz_i32_b32").reads(&[EXEC]),
    op("v_cubeid_f32", "v.cubeid.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 524)]).reads(&[EXEC]),
    op("v_cubeid_f32_e64_dpp", "v.cubeid.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 524), (&VOP3_DPP8_4G, 524), (&VOP3_DPP16_4C, 524)]).of("v_cubeid_f32").reads(&[EXEC]),
    op("v_cubema_f32", "v.cubema.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 527)]).reads(&[EXEC]),
    op("v_cubema_f32_e64_dpp", "v.cubema.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 527), (&VOP3_DPP8_4G, 527), (&VOP3_DPP16_4C, 527)]).of("v_cubema_f32").reads(&[EXEC]),
    op("v_cubesc_f32", "v.cubesc.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 525)]).reads(&[EXEC]),
    op("v_cubesc_f32_e64_dpp", "v.cubesc.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 525), (&VOP3_DPP8_4G, 525), (&VOP3_DPP16_4C, 525)]).of("v_cubesc_f32").reads(&[EXEC]),
    op("v_cubetc_f32", "v.cubetc.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 526)]).reads(&[EXEC]),
    op("v_cubetc_f32_e64_dpp", "v.cubetc.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 526), (&VOP3_DPP8_4G, 526), (&VOP3_DPP16_4C, 526)]).of("v_cubetc_f32").reads(&[EXEC]),
    op("v_cvt_f16_f32", "v.cvt.f16.f32", Valu, &[Partial], WF16V_RF32VSCKNM, &[(&VOP1_2, 10), (&VOP3_2C, 394)]).reads(&[EXEC]),
    op("v_cvt_f16_f32_dpp", "v.cvt.f16.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF32VNM, &[(&VOP1_DPP8_2, 10), (&VOP1_DPP8_2A, 10), (&VOP1_DPP16_2A, 10)]).of("v_cvt_f16_f32").reads(&[EXEC]),
    op("v_cvt_f16_f32_e32", "v.cvt.f16.f32", Valu, &[Partial], WF16V_RF32VSCKNM, &[(&VOP1_2, 10)]).of("v_cvt_f16_f32").reads(&[EXEC]),
    op("v_cvt_f16_f32_e64", "v.cvt.f16.f32", Valu, &[Partial], WF16V_RF32VSCKNM, &[(&VOP3_2C, 394)]).of("v_cvt_f16_f32").reads(&[EXEC]),
    op("v_cvt_f16_f32_e64_dpp", "v.cvt.f16.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF32VNM, &[(&VOP3_DPP8_2F, 394), (&VOP3_DPP8_2G, 394), (&VOP3_DPP16_2C, 394)]).of("v_cvt_f16_f32").reads(&[EXEC]),
    op("v_cvt_f16_i16", "v.cvt.f16.i16", Valu, &[Partial], WF16V_RI16VSCK, &[(&VOP1_2, 81), (&VOP3_2D, 465)]).reads(&[EXEC]),
    op("v_cvt_f16_i16_dpp", "v.cvt.f16.i16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RI16V, &[(&VOP1_DPP8_2, 81), (&VOP1_DPP8_2A, 81), (&VOP1_DPP16_2, 81)]).of("v_cvt_f16_i16").reads(&[EXEC]),
    op("v_cvt_f16_i16_e32", "v.cvt.f16.i16", Valu, &[Partial], WF16V_RI16VSCK, &[(&VOP1_2, 81)]).of("v_cvt_f16_i16").reads(&[EXEC]),
    op("v_cvt_f16_i16_e64", "v.cvt.f16.i16", Valu, &[Partial], WF16V_RI16VSCK, &[(&VOP3_2D, 465)]).of("v_cvt_f16_i16").reads(&[EXEC]),
    op("v_cvt_f16_i16_e64_dpp", "v.cvt.f16.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RI16V, &[(&VOP3_DPP8_2H, 465), (&VOP3_DPP8_2I, 465), (&VOP3_DPP16_2D, 465)]).of("v_cvt_f16_i16").reads(&[EXEC]),
    op("v_cvt_f16_u16", "v.cvt.f16.u16", Valu, &[Partial], WF16V_RI16VSCK, &[(&VOP1_2, 80), (&VOP3_2D, 464)]).reads(&[EXEC]),
    op("v_cvt_f16_u16_dpp", "v.cvt.f16.u16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RI16V, &[(&VOP1_DPP8_2, 80), (&VOP1_DPP8_2A, 80), (&VOP1_DPP16_2, 80)]).of("v_cvt_f16_u16").reads(&[EXEC]),
    op("v_cvt_f16_u16_e32", "v.cvt.f16.u16", Valu, &[Partial], WF16V_RI16VSCK, &[(&VOP1_2, 80)]).of("v_cvt_f16_u16").reads(&[EXEC]),
    op("v_cvt_f16_u16_e64", "v.cvt.f16.u16", Valu, &[Partial], WF16V_RI16VSCK, &[(&VOP3_2D, 464)]).of("v_cvt_f16_u16").reads(&[EXEC]),
    op("v_cvt_f16_u16_e64_dpp", "v.cvt.f16.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RI16V, &[(&VOP3_DPP8_2H, 464), (&VOP3_DPP8_2I, 464), (&VOP3_DPP16_2D, 464)]).of("v_cvt_f16_u16").reads(&[EXEC]),
    op("v_cvt_f32_bf8", "v.cvt.f32.bf8", Valu, &[], WF32V_RP8VSCK, &[(&VOP1_2, 109), (&VOP3_2E, 493)]).reads(&[EXEC]),
    op("v_cvt_f32_bf8_dpp", "v.cvt.f32.bf8.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RP8V, &[(&VOP1_DPP8_2, 109), (&VOP1_DPP8_2A, 109), (&VOP1_DPP16_2, 109)]).of("v_cvt_f32_bf8").reads(&[EXEC]),
    op("v_cvt_f32_bf8_e32", "v.cvt.f32.bf8", Valu, &[], WF32V_RP8VSCK, &[(&VOP1_2, 109)]).of("v_cvt_f32_bf8").reads(&[EXEC]),
    op("v_cvt_f32_bf8_e64", "v.cvt.f32.bf8", Valu, &[], WF32V_RP8VSCK, &[(&VOP3_2E, 493)]).of("v_cvt_f32_bf8").reads(&[EXEC]),
    op("v_cvt_f32_bf8_e64_dpp", "v.cvt.f32.bf8.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RP8V, &[(&VOP3_DPP8_2J, 493), (&VOP3_DPP8_2K, 493), (&VOP3_DPP16_2E, 493)]).of("v_cvt_f32_bf8").reads(&[EXEC]),
    op("v_cvt_f32_f16", "v.cvt.f32.f16", Valu, &[], WF32V_RF16VSCKNM, &[(&VOP1_2, 11), (&VOP3_2F, 395)]).reads(&[EXEC]),
    op("v_cvt_f32_f16_dpp", "v.cvt.f32.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF16VNM, &[(&VOP1_DPP8_2, 11), (&VOP1_DPP8_2A, 11), (&VOP1_DPP16_2A, 11)]).of("v_cvt_f32_f16").reads(&[EXEC]),
    op("v_cvt_f32_f16_e32", "v.cvt.f32.f16", Valu, &[], WF32V_RF16VSCKNM, &[(&VOP1_2, 11)]).of("v_cvt_f32_f16").reads(&[EXEC]),
    op("v_cvt_f32_f16_e64", "v.cvt.f32.f16", Valu, &[], WF32V_RF16VSCKNM, &[(&VOP3_2F, 395)]).of("v_cvt_f32_f16").reads(&[EXEC]),
    op("v_cvt_f32_f16_e64_dpp", "v.cvt.f32.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF16VNM, &[(&VOP3_DPP8_2L, 395), (&VOP3_DPP8_2M, 395), (&VOP3_DPP16_2F, 395)]).of("v_cvt_f32_f16").reads(&[EXEC]),
    op("v_cvt_f32_f64", "v.cvt.f32.f64", Valu, &[NoClause], WF32V_RF64VSCKNM, &[(&VOP1_2, 15), (&VOP3_2B, 399)]).reads(&[EXEC]),
    op("v_cvt_f32_f64_e32", "v.cvt.f32.f64", Valu, &[NoClause], WF32V_RF64VSCKNM, &[(&VOP1_2, 15)]).of("v_cvt_f32_f64").reads(&[EXEC]),
    op("v_cvt_f32_f64_e64", "v.cvt.f32.f64", Valu, &[NoClause], WF32V_RF64VSCKNM, &[(&VOP3_2B, 399)]).of("v_cvt_f32_f64").reads(&[EXEC]),
    op("v_cvt_f32_fp8", "v.cvt.f32.fp8", Valu, &[], WF32V_RP8VSCK, &[(&VOP1_2, 108), (&VOP3_2E, 492)]).reads(&[EXEC]),
    op("v_cvt_f32_fp8_dpp", "v.cvt.f32.fp8.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RP8V, &[(&VOP1_DPP8_2, 108), (&VOP1_DPP8_2A, 108), (&VOP1_DPP16_2, 108)]).of("v_cvt_f32_fp8").reads(&[EXEC]),
    op("v_cvt_f32_fp8_e32", "v.cvt.f32.fp8", Valu, &[], WF32V_RP8VSCK, &[(&VOP1_2, 108)]).of("v_cvt_f32_fp8").reads(&[EXEC]),
    op("v_cvt_f32_fp8_e64", "v.cvt.f32.fp8", Valu, &[], WF32V_RP8VSCK, &[(&VOP3_2E, 492)]).of("v_cvt_f32_fp8").reads(&[EXEC]),
    op("v_cvt_f32_fp8_e64_dpp", "v.cvt.f32.fp8.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RP8V, &[(&VOP3_DPP8_2J, 492), (&VOP3_DPP8_2K, 492), (&VOP3_DPP16_2E, 492)]).of("v_cvt_f32_fp8").reads(&[EXEC]),
    op("v_cvt_f32_i32", "v.cvt.f32.i32", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 5), (&VOP3_2G, 389)]).reads(&[EXEC]),
    op("v_cvt_f32_i32_dpp", "v.cvt.f32.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP1_DPP8_2, 5), (&VOP1_DPP8_2A, 5), (&VOP1_DPP16_2, 5)]).of("v_cvt_f32_i32").reads(&[EXEC]),
    op("v_cvt_f32_i32_e32", "v.cvt.f32.i32", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 5)]).of("v_cvt_f32_i32").reads(&[EXEC]),
    op("v_cvt_f32_i32_e64", "v.cvt.f32.i32", Valu, &[], WF32V_RI32VSCK, &[(&VOP3_2G, 389)]).of("v_cvt_f32_i32").reads(&[EXEC]),
    op("v_cvt_f32_i32_e64_dpp", "v.cvt.f32.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP3_DPP8_2N, 389), (&VOP3_DPP8_2O, 389), (&VOP3_DPP16_2G, 389)]).of("v_cvt_f32_i32").reads(&[EXEC]),
    op("v_cvt_f32_u32", "v.cvt.f32.u32", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 6), (&VOP3_2G, 390)]).reads(&[EXEC]),
    op("v_cvt_f32_u32_dpp", "v.cvt.f32.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP1_DPP8_2, 6), (&VOP1_DPP8_2A, 6), (&VOP1_DPP16_2, 6)]).of("v_cvt_f32_u32").reads(&[EXEC]),
    op("v_cvt_f32_u32_e32", "v.cvt.f32.u32", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 6)]).of("v_cvt_f32_u32").reads(&[EXEC]),
    op("v_cvt_f32_u32_e64", "v.cvt.f32.u32", Valu, &[], WF32V_RI32VSCK, &[(&VOP3_2G, 390)]).of("v_cvt_f32_u32").reads(&[EXEC]),
    op("v_cvt_f32_u32_e64_dpp", "v.cvt.f32.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP3_DPP8_2N, 390), (&VOP3_DPP8_2O, 390), (&VOP3_DPP16_2G, 390)]).of("v_cvt_f32_u32").reads(&[EXEC]),
    op("v_cvt_f32_ubyte0", "v.cvt.f32.u80", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 17), (&VOP3_2G, 401)]).reads(&[EXEC]),
    op("v_cvt_f32_ubyte0_dpp", "v.cvt.f32.u80.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP1_DPP8_2, 17), (&VOP1_DPP8_2A, 17), (&VOP1_DPP16_2, 17)]).of("v_cvt_f32_ubyte0").reads(&[EXEC]),
    op("v_cvt_f32_ubyte0_e32", "v.cvt.f32.u80", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 17)]).of("v_cvt_f32_ubyte0").reads(&[EXEC]),
    op("v_cvt_f32_ubyte0_e64", "v.cvt.f32.u80", Valu, &[], WF32V_RI32VSCK, &[(&VOP3_2G, 401)]).of("v_cvt_f32_ubyte0").reads(&[EXEC]),
    op("v_cvt_f32_ubyte0_e64_dpp", "v.cvt.f32.u80.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP3_DPP8_2N, 401), (&VOP3_DPP8_2O, 401), (&VOP3_DPP16_2G, 401)]).of("v_cvt_f32_ubyte0").reads(&[EXEC]),
    op("v_cvt_f32_ubyte1", "v.cvt.f32.u81", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 18), (&VOP3_2G, 402)]).reads(&[EXEC]),
    op("v_cvt_f32_ubyte1_dpp", "v.cvt.f32.u81.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP1_DPP8_2, 18), (&VOP1_DPP8_2A, 18), (&VOP1_DPP16_2, 18)]).of("v_cvt_f32_ubyte1").reads(&[EXEC]),
    op("v_cvt_f32_ubyte1_e32", "v.cvt.f32.u81", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 18)]).of("v_cvt_f32_ubyte1").reads(&[EXEC]),
    op("v_cvt_f32_ubyte1_e64", "v.cvt.f32.u81", Valu, &[], WF32V_RI32VSCK, &[(&VOP3_2G, 402)]).of("v_cvt_f32_ubyte1").reads(&[EXEC]),
    op("v_cvt_f32_ubyte1_e64_dpp", "v.cvt.f32.u81.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP3_DPP8_2N, 402), (&VOP3_DPP8_2O, 402), (&VOP3_DPP16_2G, 402)]).of("v_cvt_f32_ubyte1").reads(&[EXEC]),
    op("v_cvt_f32_ubyte2", "v.cvt.f32.u82", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 19), (&VOP3_2G, 403)]).reads(&[EXEC]),
    op("v_cvt_f32_ubyte2_dpp", "v.cvt.f32.u82.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP1_DPP8_2, 19), (&VOP1_DPP8_2A, 19), (&VOP1_DPP16_2, 19)]).of("v_cvt_f32_ubyte2").reads(&[EXEC]),
    op("v_cvt_f32_ubyte2_e32", "v.cvt.f32.u82", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 19)]).of("v_cvt_f32_ubyte2").reads(&[EXEC]),
    op("v_cvt_f32_ubyte2_e64", "v.cvt.f32.u82", Valu, &[], WF32V_RI32VSCK, &[(&VOP3_2G, 403)]).of("v_cvt_f32_ubyte2").reads(&[EXEC]),
    op("v_cvt_f32_ubyte2_e64_dpp", "v.cvt.f32.u82.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP3_DPP8_2N, 403), (&VOP3_DPP8_2O, 403), (&VOP3_DPP16_2G, 403)]).of("v_cvt_f32_ubyte2").reads(&[EXEC]),
    op("v_cvt_f32_ubyte3", "v.cvt.f32.u83", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 20), (&VOP3_2G, 404)]).reads(&[EXEC]),
    op("v_cvt_f32_ubyte3_dpp", "v.cvt.f32.u83.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP1_DPP8_2, 20), (&VOP1_DPP8_2A, 20), (&VOP1_DPP16_2, 20)]).of("v_cvt_f32_ubyte3").reads(&[EXEC]),
    op("v_cvt_f32_ubyte3_e32", "v.cvt.f32.u83", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 20)]).of("v_cvt_f32_ubyte3").reads(&[EXEC]),
    op("v_cvt_f32_ubyte3_e64", "v.cvt.f32.u83", Valu, &[], WF32V_RI32VSCK, &[(&VOP3_2G, 404)]).of("v_cvt_f32_ubyte3").reads(&[EXEC]),
    op("v_cvt_f32_ubyte3_e64_dpp", "v.cvt.f32.u83.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP3_DPP8_2N, 404), (&VOP3_DPP8_2O, 404), (&VOP3_DPP16_2G, 404)]).of("v_cvt_f32_ubyte3").reads(&[EXEC]),
    op("v_cvt_f64_f32", "v.cvt.f64.f32", Valu, &[NoClause], WF64V_RF32VSCKNM, &[(&VOP1_2, 16), (&VOP3_2B, 400)]).reads(&[EXEC]),
    op("v_cvt_f64_f32_e32", "v.cvt.f64.f32", Valu, &[NoClause], WF64V_RF32VSCKNM, &[(&VOP1_2, 16)]).of("v_cvt_f64_f32").reads(&[EXEC]),
    op("v_cvt_f64_f32_e64", "v.cvt.f64.f32", Valu, &[NoClause], WF64V_RF32VSCKNM, &[(&VOP3_2B, 400)]).of("v_cvt_f64_f32").reads(&[EXEC]),
    op("v_cvt_f64_i32", "v.cvt.f64.i32", Valu, &[NoClause], WF64V_RI32VSCK, &[(&VOP1_2, 4), (&VOP3_2G, 388)]).reads(&[EXEC]),
    op("v_cvt_f64_i32_e32", "v.cvt.f64.i32", Valu, &[NoClause], WF64V_RI32VSCK, &[(&VOP1_2, 4)]).of("v_cvt_f64_i32").reads(&[EXEC]),
    op("v_cvt_f64_i32_e64", "v.cvt.f64.i32", Valu, &[NoClause], WF64V_RI32VSCK, &[(&VOP3_2G, 388)]).of("v_cvt_f64_i32").reads(&[EXEC]),
    op("v_cvt_f64_u32", "v.cvt.f64.u32", Valu, &[NoClause], WF64V_RI32VSCK, &[(&VOP1_2, 22), (&VOP3_2G, 406)]).reads(&[EXEC]),
    op("v_cvt_f64_u32_e32", "v.cvt.f64.u32", Valu, &[NoClause], WF64V_RI32VSCK, &[(&VOP1_2, 22)]).of("v_cvt_f64_u32").reads(&[EXEC]),
    op("v_cvt_f64_u32_e64", "v.cvt.f64.u32", Valu, &[NoClause], WF64V_RI32VSCK, &[(&VOP3_2G, 406)]).of("v_cvt_f64_u32").reads(&[EXEC]),
    op("v_cvt_floor_i32_f32", "v.cvt.floor.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP1_2, 13), (&VOP3_2H, 397)]).reads(&[EXEC]),
    op("v_cvt_floor_i32_f32_dpp", "v.cvt.floor.i32.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM, &[(&VOP1_DPP8_2, 13), (&VOP1_DPP8_2A, 13), (&VOP1_DPP16_2A, 13)]).of("v_cvt_floor_i32_f32").reads(&[EXEC]),
    op("v_cvt_floor_i32_f32_e32", "v.cvt.floor.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP1_2, 13)]).of("v_cvt_floor_i32_f32").reads(&[EXEC]),
    op("v_cvt_floor_i32_f32_e64", "v.cvt.floor.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP3_2H, 397)]).of("v_cvt_floor_i32_f32").reads(&[EXEC]),
    op("v_cvt_floor_i32_f32_e64_dpp", "v.cvt.floor.i32.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM, &[(&VOP3_DPP8_2P, 397), (&VOP3_DPP8_2Q, 397), (&VOP3_DPP16_2H, 397)]).of("v_cvt_floor_i32_f32").reads(&[EXEC]),
    op("v_cvt_i16_f16", "v.cvt.i16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP1_2, 83), (&VOP3_2I, 467)]).reads(&[EXEC]),
    op("v_cvt_i16_f16_dpp", "v.cvt.i16.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RF16VNM, &[(&VOP1_DPP8_2, 83), (&VOP1_DPP8_2A, 83), (&VOP1_DPP16_2A, 83)]).of("v_cvt_i16_f16").reads(&[EXEC]),
    op("v_cvt_i16_f16_e32", "v.cvt.i16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP1_2, 83)]).of("v_cvt_i16_f16").reads(&[EXEC]),
    op("v_cvt_i16_f16_e64", "v.cvt.i16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP3_2I, 467)]).of("v_cvt_i16_f16").reads(&[EXEC]),
    op("v_cvt_i16_f16_e64_dpp", "v.cvt.i16.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RF16VNM, &[(&VOP3_DPP8_2R, 467), (&VOP3_DPP8_2S, 467), (&VOP3_DPP16_2I, 467)]).of("v_cvt_i16_f16").reads(&[EXEC]),
    op("v_cvt_i32_f32", "v.cvt.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP1_2, 8), (&VOP3_2H, 392)]).reads(&[EXEC]),
    op("v_cvt_i32_f32_dpp", "v.cvt.i32.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM, &[(&VOP1_DPP8_2, 8), (&VOP1_DPP8_2A, 8), (&VOP1_DPP16_2A, 8)]).of("v_cvt_i32_f32").reads(&[EXEC]),
    op("v_cvt_i32_f32_e32", "v.cvt.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP1_2, 8)]).of("v_cvt_i32_f32").reads(&[EXEC]),
    op("v_cvt_i32_f32_e64", "v.cvt.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP3_2H, 392)]).of("v_cvt_i32_f32").reads(&[EXEC]),
    op("v_cvt_i32_f32_e64_dpp", "v.cvt.i32.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM, &[(&VOP3_DPP8_2P, 392), (&VOP3_DPP8_2Q, 392), (&VOP3_DPP16_2H, 392)]).of("v_cvt_i32_f32").reads(&[EXEC]),
    op("v_cvt_i32_f64", "v.cvt.i32.f64", Valu, &[NoClause], WI32V_RF64VSCKNM, &[(&VOP1_2, 3), (&VOP3_2H, 387)]).reads(&[EXEC]),
    op("v_cvt_i32_f64_e32", "v.cvt.i32.f64", Valu, &[NoClause], WI32V_RF64VSCKNM, &[(&VOP1_2, 3)]).of("v_cvt_i32_f64").reads(&[EXEC]),
    op("v_cvt_i32_f64_e64", "v.cvt.i32.f64", Valu, &[NoClause], WI32V_RF64VSCKNM, &[(&VOP3_2H, 387)]).of("v_cvt_i32_f64").reads(&[EXEC]),
    op("v_cvt_i32_i16", "v.cvt.i32.i16", Valu, &[], WI32V_RI16VSCK, &[(&VOP1_2, 106), (&VOP3_2J, 490)]).reads(&[EXEC]),
    op("v_cvt_i32_i16_dpp", "v.cvt.i32.i16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI16V, &[(&VOP1_DPP8_2, 106), (&VOP1_DPP8_2A, 106), (&VOP1_DPP16_2, 106)]).of("v_cvt_i32_i16").reads(&[EXEC]),
    op("v_cvt_i32_i16_e32", "v.cvt.i32.i16", Valu, &[], WI32V_RI16VSCK, &[(&VOP1_2, 106)]).of("v_cvt_i32_i16").reads(&[EXEC]),
    op("v_cvt_i32_i16_e64", "v.cvt.i32.i16", Valu, &[], WI32V_RI16VSCK, &[(&VOP3_2J, 490)]).of("v_cvt_i32_i16").reads(&[EXEC]),
    op("v_cvt_i32_i16_e64_dpp", "v.cvt.i32.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI16V, &[(&VOP3_DPP8_2T, 490), (&VOP3_DPP8_2U, 490), (&VOP3_DPP16_2J, 490)]).of("v_cvt_i32_i16").reads(&[EXEC]),
    op("v_cvt_nearest_i32_f32", "v.cvt.nearest.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP1_2, 12), (&VOP3_2H, 396)]).reads(&[EXEC]),
    op("v_cvt_nearest_i32_f32_dpp", "v.cvt.nearest.i32.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM, &[(&VOP1_DPP8_2, 12), (&VOP1_DPP8_2A, 12), (&VOP1_DPP16_2A, 12)]).of("v_cvt_nearest_i32_f32").reads(&[EXEC]),
    op("v_cvt_nearest_i32_f32_e32", "v.cvt.nearest.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP1_2, 12)]).of("v_cvt_nearest_i32_f32").reads(&[EXEC]),
    op("v_cvt_nearest_i32_f32_e64", "v.cvt.nearest.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP3_2H, 396)]).of("v_cvt_nearest_i32_f32").reads(&[EXEC]),
    op("v_cvt_nearest_i32_f32_e64_dpp", "v.cvt.nearest.i32.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM, &[(&VOP3_DPP8_2P, 396), (&VOP3_DPP8_2Q, 396), (&VOP3_DPP16_2H, 396)]).of("v_cvt_nearest_i32_f32").reads(&[EXEC]),
    op("v_cvt_norm_i16_f16", "v.cvt.norm.i16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP1_2, 99), (&VOP3_2I, 483)]).reads(&[EXEC]),
    op("v_cvt_norm_i16_f16_dpp", "v.cvt.norm.i16.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RF16VNM, &[(&VOP1_DPP8_2, 99), (&VOP1_DPP8_2A, 99), (&VOP1_DPP16_2A, 99)]).of("v_cvt_norm_i16_f16").reads(&[EXEC]),
    op("v_cvt_norm_i16_f16_e32", "v.cvt.norm.i16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP1_2, 99)]).of("v_cvt_norm_i16_f16").reads(&[EXEC]),
    op("v_cvt_norm_i16_f16_e64", "v.cvt.norm.i16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP3_2I, 483)]).of("v_cvt_norm_i16_f16").reads(&[EXEC]),
    op("v_cvt_norm_i16_f16_e64_dpp", "v.cvt.norm.i16.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RF16VNM, &[(&VOP3_DPP8_2R, 483), (&VOP3_DPP8_2S, 483), (&VOP3_DPP16_2I, 483)]).of("v_cvt_norm_i16_f16").reads(&[EXEC]),
    op("v_cvt_norm_u16_f16", "v.cvt.norm.u16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP1_2, 100), (&VOP3_2I, 484)]).reads(&[EXEC]),
    op("v_cvt_norm_u16_f16_dpp", "v.cvt.norm.u16.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RF16VNM, &[(&VOP1_DPP8_2, 100), (&VOP1_DPP8_2A, 100), (&VOP1_DPP16_2A, 100)]).of("v_cvt_norm_u16_f16").reads(&[EXEC]),
    op("v_cvt_norm_u16_f16_e32", "v.cvt.norm.u16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP1_2, 100)]).of("v_cvt_norm_u16_f16").reads(&[EXEC]),
    op("v_cvt_norm_u16_f16_e64", "v.cvt.norm.u16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP3_2I, 484)]).of("v_cvt_norm_u16_f16").reads(&[EXEC]),
    op("v_cvt_norm_u16_f16_e64_dpp", "v.cvt.norm.u16.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RF16VNM, &[(&VOP3_DPP8_2R, 484), (&VOP3_DPP8_2S, 484), (&VOP3_DPP16_2I, 484)]).of("v_cvt_norm_u16_f16").reads(&[EXEC]),
    op("v_cvt_off_f32_i4", "v.cvt.off.f32.i4", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 14), (&VOP3_2G, 398)]).reads(&[EXEC]),
    op("v_cvt_off_f32_i4_dpp", "v.cvt.off.f32.i4.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP1_DPP8_2, 14), (&VOP1_DPP8_2A, 14), (&VOP1_DPP16_2, 14)]).of("v_cvt_off_f32_i4").reads(&[EXEC]),
    op("v_cvt_off_f32_i4_e32", "v.cvt.off.f32.i4", Valu, &[], WF32V_RI32VSCK, &[(&VOP1_2, 14)]).of("v_cvt_off_f32_i4").reads(&[EXEC]),
    op("v_cvt_off_f32_i4_e64", "v.cvt.off.f32.i4", Valu, &[], WF32V_RI32VSCK, &[(&VOP3_2G, 398)]).of("v_cvt_off_f32_i4").reads(&[EXEC]),
    op("v_cvt_off_f32_i4_e64_dpp", "v.cvt.off.f32.i4.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RI32V, &[(&VOP3_DPP8_2N, 398), (&VOP3_DPP8_2O, 398), (&VOP3_DPP16_2G, 398)]).of("v_cvt_off_f32_i4").reads(&[EXEC]),
    op("v_cvt_pk_bf8_f32", "v.cvt.pk.bf8.f32", Valu, &[Partial], WP16V_RF32VSCK_RF32VSCK, &[(&VOP3_3G, 874)]).reads(&[EXEC]),
    op("v_cvt_pk_bf8_f32_e64_dpp", "v.cvt.pk.bf8.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP16V_RF32V_RF32VSC, &[(&VOP3_DPP8_3D, 874), (&VOP3_DPP8_3E, 874), (&VOP3_DPP16_3B, 874)]).of("v_cvt_pk_bf8_f32").reads(&[EXEC]),
    op("v_cvt_pk_f32_bf8", "v.cvt.pk.f32.bf8", Valu, &[], WP64V_RP16VSCK, &[(&VOP1_2, 111), (&VOP3_2J, 495)]).reads(&[EXEC]),
    op("v_cvt_pk_f32_bf8_e32", "v.cvt.pk.f32.bf8", Valu, &[], WP64V_RP16VSCK, &[(&VOP1_2, 111)]).of("v_cvt_pk_f32_bf8").reads(&[EXEC]),
    op("v_cvt_pk_f32_bf8_e64", "v.cvt.pk.f32.bf8", Valu, &[], WP64V_RP16VSCK, &[(&VOP3_2J, 495)]).of("v_cvt_pk_f32_bf8").reads(&[EXEC]),
    op("v_cvt_pk_f32_fp8", "v.cvt.pk.f32.fp8", Valu, &[], WP64V_RP16VSCK, &[(&VOP1_2, 110), (&VOP3_2J, 494)]).reads(&[EXEC]),
    op("v_cvt_pk_f32_fp8_e32", "v.cvt.pk.f32.fp8", Valu, &[], WP64V_RP16VSCK, &[(&VOP1_2, 110)]).of("v_cvt_pk_f32_fp8").reads(&[EXEC]),
    op("v_cvt_pk_f32_fp8_e64", "v.cvt.pk.f32.fp8", Valu, &[], WP64V_RP16VSCK, &[(&VOP3_2J, 494)]).of("v_cvt_pk_f32_fp8").reads(&[EXEC]),
    op("v_cvt_pk_fp8_f32", "v.cvt.pk.fp8.f32", Valu, &[Partial], WP16V_RF32VSCK_RF32VSCK, &[(&VOP3_3G, 873)]).reads(&[EXEC]),
    op("v_cvt_pk_fp8_f32_e64_dpp", "v.cvt.pk.fp8.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP16V_RF32V_RF32VSC, &[(&VOP3_DPP8_3D, 873), (&VOP3_DPP8_3E, 873), (&VOP3_DPP16_3B, 873)]).of("v_cvt_pk_fp8_f32").reads(&[EXEC]),
    op("v_cvt_pk_i16_f32", "v.cvt.pk.i16.f32", Valu, &[], WP32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3H, 774)]).reads(&[EXEC]),
    op("v_cvt_pk_i16_f32_e64_dpp", "v.cvt.pk.i16.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3F, 774), (&VOP3_DPP8_3G, 774), (&VOP3_DPP16_3C, 774)]).of("v_cvt_pk_i16_f32").reads(&[EXEC]),
    op("v_cvt_pk_i16_i32", "v.cvt.pk.i16.i32", Valu, &[], WP32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 804)]).reads(&[EXEC]),
    op("v_cvt_pk_i16_i32_e64_dpp", "v.cvt.pk.i16.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 804), (&VOP3_DPP8_3C, 804), (&VOP3_DPP16_3A, 804)]).of("v_cvt_pk_i16_i32").reads(&[EXEC]),
    op("v_cvt_pk_norm_i16_f16", "v.cvt.pk.norm.i16.f16", Valu, &[], WP32V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3I, 786)]).reads(&[EXEC]),
    op("v_cvt_pk_norm_i16_f16_e64_dpp", "v.cvt.pk.norm.i16.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3H, 786), (&VOP3_DPP8_3I, 786), (&VOP3_DPP16_3D, 786)]).of("v_cvt_pk_norm_i16_f16").reads(&[EXEC]),
    op("v_cvt_pk_norm_i16_f32", "v.cvt.pk.norm.i16.f32", Valu, &[], WP32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3H, 801)]).reads(&[EXEC]),
    op("v_cvt_pk_norm_i16_f32_e64_dpp", "v.cvt.pk.norm.i16.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3F, 801), (&VOP3_DPP8_3G, 801), (&VOP3_DPP16_3C, 801)]).of("v_cvt_pk_norm_i16_f32").reads(&[EXEC]),
    op("v_cvt_pk_norm_u16_f16", "v.cvt.pk.norm.u16.f16", Valu, &[], WP32V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3I, 787)]).reads(&[EXEC]),
    op("v_cvt_pk_norm_u16_f16_e64_dpp", "v.cvt.pk.norm.u16.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3H, 787), (&VOP3_DPP8_3I, 787), (&VOP3_DPP16_3D, 787)]).of("v_cvt_pk_norm_u16_f16").reads(&[EXEC]),
    op("v_cvt_pk_norm_u16_f32", "v.cvt.pk.norm.u16.f32", Valu, &[], WP32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3H, 802)]).reads(&[EXEC]),
    op("v_cvt_pk_norm_u16_f32_e64_dpp", "v.cvt.pk.norm.u16.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3F, 802), (&VOP3_DPP8_3G, 802), (&VOP3_DPP16_3C, 802)]).of("v_cvt_pk_norm_u16_f32").reads(&[EXEC]),
    op("v_cvt_pk_rtz_f16_f32", "v.cvt.pk.rtz.f16.f32", Valu, &[], WP32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 47), (&VOP3_3H, 303)]).reads(&[EXEC]),
    op("v_cvt_pk_rtz_f16_f32_dpp", "v.cvt.pk.rtz.f16.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RF32VNM_RF32VNM, &[(&VOP2_DPP8_3, 47), (&VOP2_DPP8_3A, 47), (&VOP2_DPP16_3, 47)]).of("v_cvt_pk_rtz_f16_f32").reads(&[EXEC]),
    op("v_cvt_pk_rtz_f16_f32_e32", "v.cvt.pk.rtz.f16.f32", Valu, &[], WP32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 47)]).of("v_cvt_pk_rtz_f16_f32").reads(&[EXEC]),
    op("v_cvt_pk_rtz_f16_f32_e64", "v.cvt.pk.rtz.f16.f32", Valu, &[], WP32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3H, 303)]).of("v_cvt_pk_rtz_f16_f32").reads(&[EXEC]),
    op("v_cvt_pk_rtz_f16_f32_e64_dpp", "v.cvt.pk.rtz.f16.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3F, 303), (&VOP3_DPP8_3G, 303), (&VOP3_DPP16_3C, 303)]).of("v_cvt_pk_rtz_f16_f32").reads(&[EXEC]),
    op("v_cvt_pk_u16_f32", "v.cvt.pk.u16.f32", Valu, &[], WP32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3H, 775)]).reads(&[EXEC]),
    op("v_cvt_pk_u16_f32_e64_dpp", "v.cvt.pk.u16.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3F, 775), (&VOP3_DPP8_3G, 775), (&VOP3_DPP16_3C, 775)]).of("v_cvt_pk_u16_f32").reads(&[EXEC]),
    op("v_cvt_pk_u16_u32", "v.cvt.pk.u16.u32", Valu, &[], WP32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 803)]).reads(&[EXEC]),
    op("v_cvt_pk_u16_u32_e64_dpp", "v.cvt.pk.u16.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 803), (&VOP3_DPP8_3C, 803), (&VOP3_DPP16_3A, 803)]).of("v_cvt_pk_u16_u32").reads(&[EXEC]),
    op("v_cvt_pk_u8_f32", "v.cvt.pk.u8.f32", Valu, &[], WI32V_RF32VSCKNM_RI32VSCK_RI32VSCK, &[(&VOP3_4E, 550)]).reads(&[EXEC]),
    op("v_cvt_pk_u8_f32_e64_dpp", "v.cvt.pk.u8.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4H, 550), (&VOP3_DPP8_4I, 550), (&VOP3_DPP16_4D, 550)]).of("v_cvt_pk_u8_f32").reads(&[EXEC]),
    op("v_cvt_sr_bf8_f32", "v.cvt.sr.bf8.f32", Valu, &[Partial], WP8V_RF32VSCK_RI32VSCK, &[(&VOP3_3E, 876)]).reads(&[EXEC]),
    op("v_cvt_sr_bf8_f32_e64_dpp", "v.cvt.sr.bf8.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP8V_RF32V_RI32VSC, &[(&VOP3_DPP8_3B, 876), (&VOP3_DPP8_3C, 876), (&VOP3_DPP16_3A, 876)]).of("v_cvt_sr_bf8_f32").reads(&[EXEC]),
    op("v_cvt_sr_fp8_f32", "v.cvt.sr.fp8.f32", Valu, &[Partial], WP8V_RF32VSCK_RI32VSCK, &[(&VOP3_3E, 875)]).reads(&[EXEC]),
    op("v_cvt_sr_fp8_f32_e64_dpp", "v.cvt.sr.fp8.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP8V_RF32V_RI32VSC, &[(&VOP3_DPP8_3B, 875), (&VOP3_DPP8_3C, 875), (&VOP3_DPP16_3A, 875)]).of("v_cvt_sr_fp8_f32").reads(&[EXEC]),
    op("v_cvt_u16_f16", "v.cvt.u16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP1_2, 82), (&VOP3_2I, 466)]).reads(&[EXEC]),
    op("v_cvt_u16_f16_dpp", "v.cvt.u16.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RF16VNM, &[(&VOP1_DPP8_2, 82), (&VOP1_DPP8_2A, 82), (&VOP1_DPP16_2A, 82)]).of("v_cvt_u16_f16").reads(&[EXEC]),
    op("v_cvt_u16_f16_e32", "v.cvt.u16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP1_2, 82)]).of("v_cvt_u16_f16").reads(&[EXEC]),
    op("v_cvt_u16_f16_e64", "v.cvt.u16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP3_2I, 466)]).of("v_cvt_u16_f16").reads(&[EXEC]),
    op("v_cvt_u16_f16_e64_dpp", "v.cvt.u16.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RF16VNM, &[(&VOP3_DPP8_2R, 466), (&VOP3_DPP8_2S, 466), (&VOP3_DPP16_2I, 466)]).of("v_cvt_u16_f16").reads(&[EXEC]),
    op("v_cvt_u32_f32", "v.cvt.u32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP1_2, 7), (&VOP3_2H, 391)]).reads(&[EXEC]),
    op("v_cvt_u32_f32_dpp", "v.cvt.u32.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM, &[(&VOP1_DPP8_2, 7), (&VOP1_DPP8_2A, 7), (&VOP1_DPP16_2A, 7)]).of("v_cvt_u32_f32").reads(&[EXEC]),
    op("v_cvt_u32_f32_e32", "v.cvt.u32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP1_2, 7)]).of("v_cvt_u32_f32").reads(&[EXEC]),
    op("v_cvt_u32_f32_e64", "v.cvt.u32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP3_2H, 391)]).of("v_cvt_u32_f32").reads(&[EXEC]),
    op("v_cvt_u32_f32_e64_dpp", "v.cvt.u32.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM, &[(&VOP3_DPP8_2P, 391), (&VOP3_DPP8_2Q, 391), (&VOP3_DPP16_2H, 391)]).of("v_cvt_u32_f32").reads(&[EXEC]),
    op("v_cvt_u32_f64", "v.cvt.u32.f64", Valu, &[NoClause], WI32V_RF64VSCKNM, &[(&VOP1_2, 21), (&VOP3_2H, 405)]).reads(&[EXEC]),
    op("v_cvt_u32_f64_e32", "v.cvt.u32.f64", Valu, &[NoClause], WI32V_RF64VSCKNM, &[(&VOP1_2, 21)]).of("v_cvt_u32_f64").reads(&[EXEC]),
    op("v_cvt_u32_f64_e64", "v.cvt.u32.f64", Valu, &[NoClause], WI32V_RF64VSCKNM, &[(&VOP3_2H, 405)]).of("v_cvt_u32_f64").reads(&[EXEC]),
    op("v_cvt_u32_u16", "v.cvt.u32.u16", Valu, &[], WI32V_RI16VSCK, &[(&VOP1_2, 107), (&VOP3_2J, 491)]).reads(&[EXEC]),
    op("v_cvt_u32_u16_dpp", "v.cvt.u32.u16.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI16V, &[(&VOP1_DPP8_2, 107), (&VOP1_DPP8_2A, 107), (&VOP1_DPP16_2, 107)]).of("v_cvt_u32_u16").reads(&[EXEC]),
    op("v_cvt_u32_u16_e32", "v.cvt.u32.u16", Valu, &[], WI32V_RI16VSCK, &[(&VOP1_2, 107)]).of("v_cvt_u32_u16").reads(&[EXEC]),
    op("v_cvt_u32_u16_e64", "v.cvt.u32.u16", Valu, &[], WI32V_RI16VSCK, &[(&VOP3_2J, 491)]).of("v_cvt_u32_u16").reads(&[EXEC]),
    op("v_cvt_u32_u16_e64_dpp", "v.cvt.u32.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI16V, &[(&VOP3_DPP8_2T, 491), (&VOP3_DPP8_2U, 491), (&VOP3_DPP16_2J, 491)]).of("v_cvt_u32_u16").reads(&[EXEC]),
    op("v_div_fixup_f16", "v.div.fixup.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 596)]).reads(&[EXEC]),
    op("v_div_fixup_f16_e64_dpp", "v.div.fixup.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 596), (&VOP3_DPP8_4K, 596), (&VOP3_DPP16_4E, 596)]).of("v_div_fixup_f16").reads(&[EXEC]),
    op("v_div_fixup_f32", "v.div.fixup.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 551)]).reads(&[EXEC]),
    op("v_div_fixup_f64", "v.div.fixup.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_4D, 552)]).reads(&[EXEC]),
    op("v_div_fmas_f32", "v.div.fmas.f32", Valu, &[DivFmas], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 567)]).reads(&[EXEC, MASK]),
    op("v_div_fmas_f64", "v.div.fmas.f64", Valu, &[NoClause, DivFmas], WF64V_RF64VSCKNM_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_4D, 568)]).reads(&[EXEC, MASK]),
    op("v_div_scale_f32", "v.div.scale.f32", Valu, &[], WF32V_WI32S_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3SD_5A, 764)]).reads(&[EXEC]),
    op("v_div_scale_f64", "v.div.scale.f64", Valu, &[NoClause], WF64V_WI32S_RF64VSCKNM_RF64VSCKNM_RF64VSCKNM, &[(&VOP3SD_5A, 765)]).reads(&[EXEC]),
    op("v_dot2_bf16_bf16", "v.dot2.bf16.bf16", Valu, &[Dot, Partial], WP16V_RP32VSCKN_RP32VSCKN_RP16VSCKN, &[(&VOP3_4G, 615)]).reads(&[EXEC]),
    op("v_dot2_bf16_bf16_e64_dpp", "v.dot2.bf16.bf16.e64.dpp", Valu, &[CrossLane, Partial, Dot, Dpp], WP16V_RP32VN_RP32VSCN_RP16VSCN, &[(&VOP3_DPP8_4L, 615), (&VOP3_DPP8_4M, 615), (&VOP3_DPP16_4F, 615)]).of("v_dot2_bf16_bf16").reads(&[EXEC]),
    op("v_dot2_f16_f16", "v.dot2.f16.f16", Valu, &[Dot, Partial], WF16V_RP32VSCKN_RP32VSCKN_RF16VSCKN, &[(&VOP3_4G, 614)]).reads(&[EXEC]),
    op("v_dot2_f16_f16_e64_dpp", "v.dot2.f16.f16.e64.dpp", Valu, &[CrossLane, Partial, Dot, Dpp], WF16V_RP32VN_RP32VSCN_RF16VSCN, &[(&VOP3_DPP8_4L, 614), (&VOP3_DPP8_4M, 614), (&VOP3_DPP16_4F, 614)]).of("v_dot2_f16_f16").reads(&[EXEC]),
    op("v_dot2_f32_bf16", "v.dot2.f32.bf16", Valu, &[Dot], WF32V_RP32VSCK_RP32VSCK_RF32VSCK, &[(&VOP3P_4, 26)]).reads(&[EXEC]),
    op("v_dot2_f32_bf16_e64_dpp", "v.dot2.f32.bf16.e64.dpp", Valu, &[CrossLane, Partial, Dot, Dpp], WF32V_RP32V_RP32VSC_RF32VSC, &[(&VOP3P_DPP8_4, 26), (&VOP3P_DPP8_4A, 26), (&VOP3P_DPP16_4, 26)]).of("v_dot2_f32_bf16").reads(&[EXEC]),
    op("v_dot2_f32_f16", "v.dot2.f32.f16", Valu, &[Dot], WF32V_RP32VSCK_RP32VSCK_RF32VSCK, &[(&VOP3P_4, 19)]).reads(&[EXEC]),
    op("v_dot2_f32_f16_e64_dpp", "v.dot2.f32.f16.e64.dpp", Valu, &[CrossLane, Partial, Dot, Dpp], WF32V_RP32V_RP32VSC_RF32VSC, &[(&VOP3P_DPP8_4, 19), (&VOP3P_DPP8_4A, 19), (&VOP3P_DPP16_4, 19)]).of("v_dot2_f32_f16").reads(&[EXEC]),
    op("v_dot4_f32_bf8_bf8", "v.dot4.f32.bf8.bf8", Valu, &[Dot], WF32V_RP32VSCK_RP32VSCK_RF32VSCK, &[(&VOP3P_4A, 39)]).reads(&[EXEC]),
    op("v_dot4_f32_bf8_fp8", "v.dot4.f32.bf8.fp8", Valu, &[Dot], WF32V_RP32VSCK_RP32VSCK_RF32VSCK, &[(&VOP3P_4A, 37)]).reads(&[EXEC]),
    op("v_dot4_f32_fp8_bf8", "v.dot4.f32.fp8.bf8", Valu, &[Dot], WF32V_RP32VSCK_RP32VSCK_RF32VSCK, &[(&VOP3P_4A, 36)]).reads(&[EXEC]),
    op("v_dot4_f32_fp8_fp8", "v.dot4.f32.fp8.fp8", Valu, &[Dot], WF32V_RP32VSCK_RP32VSCK_RF32VSCK, &[(&VOP3P_4A, 38)]).reads(&[EXEC]),
    op("v_dot4_i32_iu8", "v.dot4.i32.iu8", Valu, &[Dot], WI32V_RP32VSCK_RP32VSCK_RI32VSCK, &[(&VOP3P_4B, 22)]).reads(&[EXEC]),
    op("v_dot4_u32_u8", "v.dot4.u32.u8", Valu, &[Dot], WI32V_RP32VSCK_RP32VSCK_RI32VSCK, &[(&VOP3P_4B, 23)]).reads(&[EXEC]),
    op("v_dot8_i32_iu4", "v.dot8.i32.iu4", Valu, &[Dot], WI32V_RP32VSCK_RP32VSCK_RI32VSCK, &[(&VOP3P_4B, 24)]).reads(&[EXEC]),
    op("v_dot8_u32_u4", "v.dot8.u32.u4", Valu, &[Dot], WI32V_RP32VSCK_RP32VSCK_RI32VSCK, &[(&VOP3P_4B, 25)]).reads(&[EXEC]),
    op("v_dual_add_f32", "v.dual.add.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 4), (&VOPD_Y_3, 4)]).of("v_add_f32").reads(&[EXEC]),
    op("v_dual_add_f32_e32", "v.dual.add.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 4)]).of("v_add_f32").reads(&[EXEC]),
    op("v_dual_add_f32_e64", "v.dual.add.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_Y_3, 4)]).of("v_add_f32").reads(&[EXEC]),
    op("v_dual_add_nc_u32", "v.dual.add.nc.u32", Valu, &[Foreign], WI32V_RI32VSCK_RI32V, &[(&VOPD_Y_3, 16)]).of("v_add_nc_u32").reads(&[EXEC]),
    op("v_dual_and_b32", "v.dual.and.b32", Valu, &[Foreign], WI32V_RI32VSCK_RI32V, &[(&VOPD_Y_3, 18)]).of("v_and_b32").reads(&[EXEC]),
    op("v_dual_cndmask_b32", "v.dual.cndmask.b32", Valu, &[Foreign, MaskOfM0], WI32V_RI32VSCKNM_RI32VNM_RI32S, &[(&VOPD_X_4, 9), (&VOPD_Y_4, 9)]).of("v_cndmask_b32").reads(&[EXEC]),
    op("v_dual_cndmask_b32_e32", "v.dual.cndmask.b32", Valu, &[Foreign, MaskOfM0], WI32V_RI32VSCKNM_RI32VNM_RI32S, &[(&VOPD_X_4, 9)]).of("v_cndmask_b32").reads(&[EXEC]),
    op("v_dual_cndmask_b32_e64", "v.dual.cndmask.b32", Valu, &[Foreign, MaskOfM0], WI32V_RI32VSCKNM_RI32VNM_RI32S, &[(&VOPD_Y_4, 9)]).of("v_cndmask_b32").reads(&[EXEC]),
    op("v_dual_dot2acc_f32_bf16", "v.dual.dot2acc.f32.bf16", Valu, &[Foreign, Dot], RWF32V_RP32VSCKN_RP32VN, &[(&VOPD_X_3, 13), (&VOPD_Y_3, 13)]).of("v_dot2acc_f32_bf16").reads(&[EXEC]),
    op("v_dual_dot2acc_f32_bf16_e32", "v.dual.dot2acc.f32.bf16", Valu, &[Foreign, Dot], RWF32V_RP32VSCKN_RP32VN, &[(&VOPD_X_3, 13)]).of("v_dot2acc_f32_bf16").reads(&[EXEC]),
    op("v_dual_dot2acc_f32_bf16_e64", "v.dual.dot2acc.f32.bf16", Valu, &[Foreign, Dot], RWF32V_RP32VSCKN_RP32VN, &[(&VOPD_Y_3, 13)]).of("v_dot2acc_f32_bf16").reads(&[EXEC]),
    op("v_dual_dot2acc_f32_f16", "v.dual.dot2acc.f32.f16", Valu, &[Foreign, Dot], RWF32V_RP32VSCKN_RP32VN, &[(&VOPD_X_3, 12), (&VOPD_Y_3, 12)]).of("v_dot2acc_f32_f16").reads(&[EXEC]),
    op("v_dual_dot2acc_f32_f16_e32", "v.dual.dot2acc.f32.f16", Valu, &[Foreign, Dot], RWF32V_RP32VSCKN_RP32VN, &[(&VOPD_X_3, 12)]).of("v_dot2acc_f32_f16").reads(&[EXEC]),
    op("v_dual_dot2acc_f32_f16_e64", "v.dual.dot2acc.f32.f16", Valu, &[Foreign, Dot], RWF32V_RP32VSCKN_RP32VN, &[(&VOPD_Y_3, 12)]).of("v_dot2acc_f32_f16").reads(&[EXEC]),
    op("v_dual_fmaak_f32", "v.dual.fmaak.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM_RF32K, &[(&VOPD_X_LIT_4, 1), (&VOPD_Y_LIT_4, 1)]).of("v_fmaak_f32").reads(&[EXEC]),
    op("v_dual_fmaak_f32_e32", "v.dual.fmaak.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM_RF32K, &[(&VOPD_X_LIT_4, 1)]).of("v_fmaak_f32").reads(&[EXEC]),
    op("v_dual_fmaak_f32_e64", "v.dual.fmaak.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM_RF32K, &[(&VOPD_Y_LIT_4, 1)]).of("v_fmaak_f32").reads(&[EXEC]),
    op("v_dual_fmac_f32", "v.dual.fmac.f32", Valu, &[Foreign], RWF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 0), (&VOPD_Y_3, 0)]).of("v_fmac_f32").reads(&[EXEC]),
    op("v_dual_fmac_f32_e32", "v.dual.fmac.f32", Valu, &[Foreign], RWF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 0)]).of("v_fmac_f32").reads(&[EXEC]),
    op("v_dual_fmac_f32_e64", "v.dual.fmac.f32", Valu, &[Foreign], RWF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_Y_3, 0)]).of("v_fmac_f32").reads(&[EXEC]),
    op("v_dual_fmamk_f32", "v.dual.fmamk.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32K_RF32VNM, &[(&VOPD_X_LIT_4A, 2), (&VOPD_Y_LIT_4A, 2)]).of("v_fmamk_f32").reads(&[EXEC]),
    op("v_dual_fmamk_f32_e32", "v.dual.fmamk.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32K_RF32VNM, &[(&VOPD_X_LIT_4A, 2)]).of("v_fmamk_f32").reads(&[EXEC]),
    op("v_dual_fmamk_f32_e64", "v.dual.fmamk.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32K_RF32VNM, &[(&VOPD_Y_LIT_4A, 2)]).of("v_fmamk_f32").reads(&[EXEC]),
    op("v_dual_lshlrev_b32", "v.dual.lshlrev.b32", Valu, &[Foreign], WI32V_RI32VSCK_RI32V, &[(&VOPD_Y_3, 17)]).of("v_lshlrev_b32").reads(&[EXEC]),
    op("v_dual_max_num_f32", "v.dual.max.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 10), (&VOPD_Y_3, 10)]).of("v_max_num_f32").reads(&[EXEC]),
    op("v_dual_max_num_f32_e32", "v.dual.max.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 10)]).of("v_max_num_f32").reads(&[EXEC]),
    op("v_dual_max_num_f32_e64", "v.dual.max.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_Y_3, 10)]).of("v_max_num_f32").reads(&[EXEC]),
    op("v_dual_min_num_f32", "v.dual.min.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 11), (&VOPD_Y_3, 11)]).of("v_min_num_f32").reads(&[EXEC]),
    op("v_dual_min_num_f32_e32", "v.dual.min.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 11)]).of("v_min_num_f32").reads(&[EXEC]),
    op("v_dual_min_num_f32_e64", "v.dual.min.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_Y_3, 11)]).of("v_min_num_f32").reads(&[EXEC]),
    op("v_dual_mov_b32", "v.dual.mov.b32", Valu, &[Foreign], WI32V_RI32VSCKNM, &[(&VOPD_X_2, 8), (&VOPD_Y_2, 8)]).of("v_mov_b32").reads(&[EXEC]),
    op("v_dual_mov_b32_e32", "v.dual.mov.b32", Valu, &[Foreign], WI32V_RI32VSCKNM, &[(&VOPD_X_2, 8)]).of("v_mov_b32").reads(&[EXEC]),
    op("v_dual_mov_b32_e64", "v.dual.mov.b32", Valu, &[Foreign], WI32V_RI32VSCKNM, &[(&VOPD_Y_2, 8)]).of("v_mov_b32").reads(&[EXEC]),
    op("v_dual_mul_dx9_zero_f32", "v.dual.mul.dx9.zero.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 7), (&VOPD_Y_3, 7)]).of("v_mul_dx9_zero_f32").reads(&[EXEC]),
    op("v_dual_mul_dx9_zero_f32_e32", "v.dual.mul.dx9.zero.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 7)]).of("v_mul_dx9_zero_f32").reads(&[EXEC]),
    op("v_dual_mul_dx9_zero_f32_e64", "v.dual.mul.dx9.zero.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_Y_3, 7)]).of("v_mul_dx9_zero_f32").reads(&[EXEC]),
    op("v_dual_mul_f32", "v.dual.mul.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 3), (&VOPD_Y_3, 3)]).of("v_mul_f32").reads(&[EXEC]),
    op("v_dual_mul_f32_e32", "v.dual.mul.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 3)]).of("v_mul_f32").reads(&[EXEC]),
    op("v_dual_mul_f32_e64", "v.dual.mul.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_Y_3, 3)]).of("v_mul_f32").reads(&[EXEC]),
    op("v_dual_sub_f32", "v.dual.sub.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 5), (&VOPD_Y_3, 5)]).of("v_sub_f32").reads(&[EXEC]),
    op("v_dual_sub_f32_e32", "v.dual.sub.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 5)]).of("v_sub_f32").reads(&[EXEC]),
    op("v_dual_sub_f32_e64", "v.dual.sub.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_Y_3, 5)]).of("v_sub_f32").reads(&[EXEC]),
    op("v_dual_subrev_f32", "v.dual.subrev.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 6), (&VOPD_Y_3, 6)]).of("v_subrev_f32").reads(&[EXEC]),
    op("v_dual_subrev_f32_e32", "v.dual.subrev.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_X_3, 6)]).of("v_subrev_f32").reads(&[EXEC]),
    op("v_dual_subrev_f32_e64", "v.dual.subrev.f32", Valu, &[Foreign], WF32V_RF32VSCKNM_RF32VNM, &[(&VOPD_Y_3, 6)]).of("v_subrev_f32").reads(&[EXEC]),
    op("v_exp_f16", "v.exp.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 88), (&VOP3_2A, 472)]).reads(&[EXEC]),
    op("v_exp_f16_dpp", "v.exp.f16.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 88), (&VOP1_DPP8_2A, 88), (&VOP1_DPP16_2A, 88)]).of("v_exp_f16").reads(&[EXEC]),
    op("v_exp_f16_e32", "v.exp.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 88)]).of("v_exp_f16").reads(&[EXEC]),
    op("v_exp_f16_e64", "v.exp.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 472)]).of("v_exp_f16").reads(&[EXEC]),
    op("v_exp_f16_e64_dpp", "v.exp.f16.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 472), (&VOP3_DPP8_2C, 472), (&VOP3_DPP16_2A, 472)]).of("v_exp_f16").reads(&[EXEC]),
    op("v_exp_f32", "v.exp.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 37), (&VOP3_2B, 421)]).reads(&[EXEC]),
    op("v_exp_f32_dpp", "v.exp.f32.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 37), (&VOP1_DPP8_2A, 37), (&VOP1_DPP16_2A, 37)]).of("v_exp_f32").reads(&[EXEC]),
    op("v_exp_f32_e32", "v.exp.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 37)]).of("v_exp_f32").reads(&[EXEC]),
    op("v_exp_f32_e64", "v.exp.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP3_2B, 421)]).of("v_exp_f32").reads(&[EXEC]),
    op("v_exp_f32_e64_dpp", "v.exp.f32.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 421), (&VOP3_DPP8_2E, 421), (&VOP3_DPP16_2B, 421)]).of("v_exp_f32").reads(&[EXEC]),
    op("v_floor_f16", "v.floor.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 91), (&VOP3_2A, 475)]).reads(&[EXEC]),
    op("v_floor_f16_dpp", "v.floor.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 91), (&VOP1_DPP8_2A, 91), (&VOP1_DPP16_2A, 91)]).of("v_floor_f16").reads(&[EXEC]),
    op("v_floor_f16_e32", "v.floor.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 91)]).of("v_floor_f16").reads(&[EXEC]),
    op("v_floor_f16_e64", "v.floor.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 475)]).of("v_floor_f16").reads(&[EXEC]),
    op("v_floor_f16_e64_dpp", "v.floor.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 475), (&VOP3_DPP8_2C, 475), (&VOP3_DPP16_2A, 475)]).of("v_floor_f16").reads(&[EXEC]),
    op("v_floor_f32", "v.floor.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 36), (&VOP3_2B, 420)]).reads(&[EXEC]),
    op("v_floor_f32_dpp", "v.floor.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 36), (&VOP1_DPP8_2A, 36), (&VOP1_DPP16_2A, 36)]).of("v_floor_f32").reads(&[EXEC]),
    op("v_floor_f32_e32", "v.floor.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 36)]).of("v_floor_f32").reads(&[EXEC]),
    op("v_floor_f32_e64", "v.floor.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP3_2B, 420)]).of("v_floor_f32").reads(&[EXEC]),
    op("v_floor_f32_e64_dpp", "v.floor.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 420), (&VOP3_DPP8_2E, 420), (&VOP3_DPP16_2B, 420)]).of("v_floor_f32").reads(&[EXEC]),
    op("v_floor_f64", "v.floor.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 26), (&VOP3_2B, 410)]).reads(&[EXEC]),
    op("v_floor_f64_e32", "v.floor.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 26)]).of("v_floor_f64").reads(&[EXEC]),
    op("v_floor_f64_e64", "v.floor.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP3_2B, 410)]).of("v_floor_f64").reads(&[EXEC]),
    op("v_fma_dx9_zero_f32", "v.fma.dx9.zero.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 521)]).reads(&[EXEC]),
    op("v_fma_dx9_zero_f32_e64_dpp", "v.fma.dx9.zero.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 521), (&VOP3_DPP8_4G, 521), (&VOP3_DPP16_4C, 521)]).of("v_fma_dx9_zero_f32").reads(&[EXEC]),
    op("v_fma_f16", "v.fma.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 584)]).reads(&[EXEC]),
    op("v_fma_f16_e64_dpp", "v.fma.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 584), (&VOP3_DPP8_4K, 584), (&VOP3_DPP16_4E, 584)]).of("v_fma_f16").reads(&[EXEC]),
    op("v_fma_f32", "v.fma.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 531)]).reads(&[EXEC]),
    op("v_fma_f32_e64_dpp", "v.fma.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 531), (&VOP3_DPP8_4G, 531), (&VOP3_DPP16_4C, 531)]).of("v_fma_f32").reads(&[EXEC]),
    op("v_fma_f64", "v.fma.f64", Valu, &[NoClause, Double], WF64V_RF64VSCKNM_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_4D, 532)]).reads(&[EXEC]),
    op("v_fma_mix_f32", "v.fma.mix.f32", Valu, &[], WP32V_RP32VSCNM_RP32VSCNM_RP32VSCNM, &[(&VOP3P_4C, 32)]).reads(&[EXEC]),
    op("v_fma_mix_f32_e64_dpp", "v.fma.mix.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP32V_RP32VNM_RP32VSCNM_RP32VSCNM, &[(&VOP3P_DPP8_4B, 32), (&VOP3P_DPP8_4C, 32), (&VOP3P_DPP16_4A, 32)]).of("v_fma_mix_f32").reads(&[EXEC]),
    op("v_fma_mixhi_f16", "v.fma.mixhi.f16", Valu, &[Partial, Half], WP16V_RP32VSCNM_RP32VSCNM_RP32VSCNM, &[(&VOP3P_4C, 34)]).reads(&[EXEC]),
    op("v_fma_mixhi_f16_e64_dpp", "v.fma.mixhi.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp, Half], WP16V_RP32VNM_RP32VSCNM_RP32VSCNM, &[(&VOP3P_DPP8_4B, 34), (&VOP3P_DPP8_4C, 34), (&VOP3P_DPP16_4A, 34)]).of("v_fma_mixhi_f16").reads(&[EXEC]),
    op("v_fma_mixlo_f16", "v.fma.mixlo.f16", Valu, &[Partial, Half], WP16V_RP32VSCNM_RP32VSCNM_RP32VSCNM, &[(&VOP3P_4C, 33)]).reads(&[EXEC]),
    op("v_fma_mixlo_f16_e64_dpp", "v.fma.mixlo.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp, Half], WP16V_RP32VNM_RP32VSCNM_RP32VSCNM, &[(&VOP3P_DPP8_4B, 33), (&VOP3P_DPP8_4C, 33), (&VOP3P_DPP16_4A, 33)]).of("v_fma_mixlo_f16").reads(&[EXEC]),
    op("v_fmaak_f16", "v.fmaak.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VNM_RF16K, &[(&VOP2_LIT_4, 56)]).reads(&[EXEC]),
    op("v_fmaak_f32", "v.fmaak.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VNM_RF32K, &[(&VOP2_LIT_4, 45)]).reads(&[EXEC]),
    op("v_fmac_f16", "v.fmac.f16", Valu, &[Partial], RWF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 54), (&VOP3_3, 310)]).reads(&[EXEC]),
    op("v_fmac_f16_dpp", "v.fmac.f16.dpp", Valu, &[CrossLane, Partial, Dpp], RWF16V_RF16VNM_RF16VNM, &[(&VOP2_DPP8_3, 54), (&VOP2_DPP8_3A, 54), (&VOP2_DPP16_3, 54)]).of("v_fmac_f16").reads(&[EXEC]),
    op("v_fmac_f16_e32", "v.fmac.f16", Valu, &[Partial], RWF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 54)]).of("v_fmac_f16").reads(&[EXEC]),
    op("v_fmac_f16_e64", "v.fmac.f16", Valu, &[Partial], RWF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3, 310)]).of("v_fmac_f16").reads(&[EXEC]),
    op("v_fmac_f16_e64_dpp", "v.fmac.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], RWF16V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3L, 310), (&VOP3_DPP8_3M, 310), (&VOP3_DPP16_3F, 310)]).of("v_fmac_f16").reads(&[EXEC]),
    op("v_fmac_f32", "v.fmac.f32", Valu, &[], RWF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 43), (&VOP3_3A, 299)]).reads(&[EXEC]),
    op("v_fmac_f32_dpp", "v.fmac.f32.dpp", Valu, &[CrossLane, Partial, Dpp], RWF32V_RF32VNM_RF32VNM, &[(&VOP2_DPP8_3, 43), (&VOP2_DPP8_3A, 43), (&VOP2_DPP16_3, 43)]).of("v_fmac_f32").reads(&[EXEC]),
    op("v_fmac_f32_e32", "v.fmac.f32", Valu, &[], RWF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 43)]).of("v_fmac_f32").reads(&[EXEC]),
    op("v_fmac_f32_e64", "v.fmac.f32", Valu, &[], RWF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3A, 299)]).of("v_fmac_f32").reads(&[EXEC]),
    op("v_fmac_f32_e64_dpp", "v.fmac.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], RWF32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3N, 299), (&VOP3_DPP8_3O, 299), (&VOP3_DPP16_3G, 299)]).of("v_fmac_f32").reads(&[EXEC]),
    op("v_fmamk_f16", "v.fmamk.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16K_RF16VNM, &[(&VOP2_LIT_4A, 55)]).reads(&[EXEC]),
    op("v_fmamk_f32", "v.fmamk.f32", Valu, &[], WF32V_RF32VSCKNM_RF32K_RF32VNM, &[(&VOP2_LIT_4A, 44)]).reads(&[EXEC]),
    op("v_fract_f16", "v.fract.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 95), (&VOP3_2A, 479)]).reads(&[EXEC]),
    op("v_fract_f16_dpp", "v.fract.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 95), (&VOP1_DPP8_2A, 95), (&VOP1_DPP16_2A, 95)]).of("v_fract_f16").reads(&[EXEC]),
    op("v_fract_f16_e32", "v.fract.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 95)]).of("v_fract_f16").reads(&[EXEC]),
    op("v_fract_f16_e64", "v.fract.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 479)]).of("v_fract_f16").reads(&[EXEC]),
    op("v_fract_f16_e64_dpp", "v.fract.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 479), (&VOP3_DPP8_2C, 479), (&VOP3_DPP16_2A, 479)]).of("v_fract_f16").reads(&[EXEC]),
    op("v_fract_f32", "v.fract.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 32), (&VOP3_2B, 416)]).reads(&[EXEC]),
    op("v_fract_f32_dpp", "v.fract.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 32), (&VOP1_DPP8_2A, 32), (&VOP1_DPP16_2A, 32)]).of("v_fract_f32").reads(&[EXEC]),
    op("v_fract_f32_e32", "v.fract.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 32)]).of("v_fract_f32").reads(&[EXEC]),
    op("v_fract_f32_e64", "v.fract.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP3_2B, 416)]).of("v_fract_f32").reads(&[EXEC]),
    op("v_fract_f32_e64_dpp", "v.fract.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 416), (&VOP3_DPP8_2E, 416), (&VOP3_DPP16_2B, 416)]).of("v_fract_f32").reads(&[EXEC]),
    op("v_fract_f64", "v.fract.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 62), (&VOP3_2B, 446)]).reads(&[EXEC]),
    op("v_fract_f64_e32", "v.fract.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 62)]).of("v_fract_f64").reads(&[EXEC]),
    op("v_fract_f64_e64", "v.fract.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP3_2B, 446)]).of("v_fract_f64").reads(&[EXEC]),
    op("v_frexp_exp_i16_f16", "v.frexp.exp.i16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP1_2, 90), (&VOP3_2I, 474)]).reads(&[EXEC]),
    op("v_frexp_exp_i16_f16_dpp", "v.frexp.exp.i16.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RF16VNM, &[(&VOP1_DPP8_2, 90), (&VOP1_DPP8_2A, 90), (&VOP1_DPP16_2A, 90)]).of("v_frexp_exp_i16_f16").reads(&[EXEC]),
    op("v_frexp_exp_i16_f16_e32", "v.frexp.exp.i16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP1_2, 90)]).of("v_frexp_exp_i16_f16").reads(&[EXEC]),
    op("v_frexp_exp_i16_f16_e64", "v.frexp.exp.i16.f16", Valu, &[Partial], WI16V_RF16VSCKNM, &[(&VOP3_2I, 474)]).of("v_frexp_exp_i16_f16").reads(&[EXEC]),
    op("v_frexp_exp_i16_f16_e64_dpp", "v.frexp.exp.i16.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RF16VNM, &[(&VOP3_DPP8_2R, 474), (&VOP3_DPP8_2S, 474), (&VOP3_DPP16_2I, 474)]).of("v_frexp_exp_i16_f16").reads(&[EXEC]),
    op("v_frexp_exp_i32_f32", "v.frexp.exp.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP1_2, 63), (&VOP3_2H, 447)]).reads(&[EXEC]),
    op("v_frexp_exp_i32_f32_dpp", "v.frexp.exp.i32.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM, &[(&VOP1_DPP8_2, 63), (&VOP1_DPP8_2A, 63), (&VOP1_DPP16_2A, 63)]).of("v_frexp_exp_i32_f32").reads(&[EXEC]),
    op("v_frexp_exp_i32_f32_e32", "v.frexp.exp.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP1_2, 63)]).of("v_frexp_exp_i32_f32").reads(&[EXEC]),
    op("v_frexp_exp_i32_f32_e64", "v.frexp.exp.i32.f32", Valu, &[], WI32V_RF32VSCKNM, &[(&VOP3_2H, 447)]).of("v_frexp_exp_i32_f32").reads(&[EXEC]),
    op("v_frexp_exp_i32_f32_e64_dpp", "v.frexp.exp.i32.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF32VNM, &[(&VOP3_DPP8_2P, 447), (&VOP3_DPP8_2Q, 447), (&VOP3_DPP16_2H, 447)]).of("v_frexp_exp_i32_f32").reads(&[EXEC]),
    op("v_frexp_exp_i32_f64", "v.frexp.exp.i32.f64", Valu, &[NoClause], WI32V_RF64VSCKNM, &[(&VOP1_2, 60), (&VOP3_2H, 444)]).reads(&[EXEC]),
    op("v_frexp_exp_i32_f64_e32", "v.frexp.exp.i32.f64", Valu, &[NoClause], WI32V_RF64VSCKNM, &[(&VOP1_2, 60)]).of("v_frexp_exp_i32_f64").reads(&[EXEC]),
    op("v_frexp_exp_i32_f64_e64", "v.frexp.exp.i32.f64", Valu, &[NoClause], WI32V_RF64VSCKNM, &[(&VOP3_2H, 444)]).of("v_frexp_exp_i32_f64").reads(&[EXEC]),
    op("v_frexp_mant_f16", "v.frexp.mant.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 89), (&VOP3_2A, 473)]).reads(&[EXEC]),
    op("v_frexp_mant_f16_dpp", "v.frexp.mant.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 89), (&VOP1_DPP8_2A, 89), (&VOP1_DPP16_2A, 89)]).of("v_frexp_mant_f16").reads(&[EXEC]),
    op("v_frexp_mant_f16_e32", "v.frexp.mant.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 89)]).of("v_frexp_mant_f16").reads(&[EXEC]),
    op("v_frexp_mant_f16_e64", "v.frexp.mant.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 473)]).of("v_frexp_mant_f16").reads(&[EXEC]),
    op("v_frexp_mant_f16_e64_dpp", "v.frexp.mant.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 473), (&VOP3_DPP8_2C, 473), (&VOP3_DPP16_2A, 473)]).of("v_frexp_mant_f16").reads(&[EXEC]),
    op("v_frexp_mant_f32", "v.frexp.mant.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 64), (&VOP3_2B, 448)]).reads(&[EXEC]),
    op("v_frexp_mant_f32_dpp", "v.frexp.mant.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 64), (&VOP1_DPP8_2A, 64), (&VOP1_DPP16_2A, 64)]).of("v_frexp_mant_f32").reads(&[EXEC]),
    op("v_frexp_mant_f32_e32", "v.frexp.mant.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 64)]).of("v_frexp_mant_f32").reads(&[EXEC]),
    op("v_frexp_mant_f32_e64", "v.frexp.mant.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP3_2B, 448)]).of("v_frexp_mant_f32").reads(&[EXEC]),
    op("v_frexp_mant_f32_e64_dpp", "v.frexp.mant.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 448), (&VOP3_DPP8_2E, 448), (&VOP3_DPP16_2B, 448)]).of("v_frexp_mant_f32").reads(&[EXEC]),
    op("v_frexp_mant_f64", "v.frexp.mant.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 61), (&VOP3_2B, 445)]).reads(&[EXEC]),
    op("v_frexp_mant_f64_e32", "v.frexp.mant.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 61)]).of("v_frexp_mant_f64").reads(&[EXEC]),
    op("v_frexp_mant_f64_e64", "v.frexp.mant.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP3_2B, 445)]).of("v_frexp_mant_f64").reads(&[EXEC]),
    op("v_ldexp_f16", "v.ldexp.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RI16VSCKNM, &[(&VOP2_3, 59), (&VOP3_3, 315)]).reads(&[EXEC]),
    op("v_ldexp_f16_dpp", "v.ldexp.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RI16V, &[(&VOP2_DPP8_3, 59), (&VOP2_DPP8_3A, 59), (&VOP2_DPP16_3B, 59)]).of("v_ldexp_f16").reads(&[EXEC]),
    op("v_ldexp_f16_e32", "v.ldexp.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RI16VSCKNM, &[(&VOP2_3, 59)]).of("v_ldexp_f16").reads(&[EXEC]),
    op("v_ldexp_f16_e64", "v.ldexp.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RI16VSCKNM, &[(&VOP3_3, 315)]).of("v_ldexp_f16").reads(&[EXEC]),
    op("v_ldexp_f16_e64_dpp", "v.ldexp.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RI16VSCNM, &[(&VOP3_DPP8_3L, 315), (&VOP3_DPP8_3M, 315), (&VOP3_DPP16_3F, 315)]).of("v_ldexp_f16").reads(&[EXEC]),
    op("v_ldexp_f32", "v.ldexp.f32", Valu, &[], WF32V_RF32VSCKNM_RI32VSCK, &[(&VOP3_3J, 796)]).reads(&[EXEC]),
    op("v_ldexp_f32_e64_dpp", "v.ldexp.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RI32VSC, &[(&VOP3_DPP8_3J, 796), (&VOP3_DPP8_3K, 796), (&VOP3_DPP16_3E, 796)]).of("v_ldexp_f32").reads(&[EXEC]),
    op("v_ldexp_f64", "v.ldexp.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RI32VSCK, &[(&VOP3_3J, 811)]).reads(&[EXEC]),
    op("v_lerp_u8", "v.lerp.u8", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 533)]).reads(&[EXEC]),
    op("v_lerp_u8_e64_dpp", "v.lerp.u8.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 533), (&VOP3_DPP8_4A, 533), (&VOP3_DPP16_4, 533)]).of("v_lerp_u8").reads(&[EXEC]),
    op("v_log_f16", "v.log.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 87), (&VOP3_2A, 471)]).reads(&[EXEC]),
    op("v_log_f16_dpp", "v.log.f16.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 87), (&VOP1_DPP8_2A, 87), (&VOP1_DPP16_2A, 87)]).of("v_log_f16").reads(&[EXEC]),
    op("v_log_f16_e32", "v.log.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 87)]).of("v_log_f16").reads(&[EXEC]),
    op("v_log_f16_e64", "v.log.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 471)]).of("v_log_f16").reads(&[EXEC]),
    op("v_log_f16_e64_dpp", "v.log.f16.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 471), (&VOP3_DPP8_2C, 471), (&VOP3_DPP16_2A, 471)]).of("v_log_f16").reads(&[EXEC]),
    op("v_log_f32", "v.log.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 39), (&VOP3_2B, 423)]).reads(&[EXEC]),
    op("v_log_f32_dpp", "v.log.f32.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 39), (&VOP1_DPP8_2A, 39), (&VOP1_DPP16_2A, 39)]).of("v_log_f32").reads(&[EXEC]),
    op("v_log_f32_e32", "v.log.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 39)]).of("v_log_f32").reads(&[EXEC]),
    op("v_log_f32_e64", "v.log.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP3_2B, 423)]).of("v_log_f32").reads(&[EXEC]),
    op("v_log_f32_e64_dpp", "v.log.f32.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 423), (&VOP3_DPP8_2E, 423), (&VOP3_DPP16_2B, 423)]).of("v_log_f32").reads(&[EXEC]),
    op("v_lshl_add_u32", "v.lshl.add.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 582)]).calc(ShlAdd, [At(1), At(2), At(3)]).reads(&[EXEC]),
    op("v_lshl_add_u32_e64_dpp", "v.lshl.add.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 582), (&VOP3_DPP8_4A, 582), (&VOP3_DPP16_4, 582)]).of("v_lshl_add_u32").reads(&[EXEC]),
    op("v_lshl_or_b32", "v.lshl.or.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 598)]).calc(ShlOr, [At(1), At(2), At(3)]).reads(&[EXEC]),
    op("v_lshl_or_b32_e64_dpp", "v.lshl.or.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 598), (&VOP3_DPP8_4A, 598), (&VOP3_DPP16_4, 598)]).of("v_lshl_or_b32").reads(&[EXEC]),
    op("v_lshlrev_b16", "v.lshlrev.b16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 824)]).reads(&[EXEC]),
    op("v_lshlrev_b16_e64_dpp", "v.lshlrev.b16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 824), (&VOP3_DPP8_3A, 824), (&VOP3_DPP16_3, 824)]).of("v_lshlrev_b16").reads(&[EXEC]),
    op("v_lshlrev_b32", "v.lshlrev.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 24), (&VOP3_3E, 280)]).calc(ShlAdd, [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_lshlrev_b32_dpp", "v.lshlrev.b32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 24), (&VOP2_DPP8_3A, 24), (&VOP2_DPP16_3A, 24)]).of("v_lshlrev_b32").reads(&[EXEC]),
    op("v_lshlrev_b32_e32", "v.lshlrev.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 24)]).of("v_lshlrev_b32").calc(ShlAdd, [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_lshlrev_b32_e64", "v.lshlrev.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 280)]).of("v_lshlrev_b32").calc(ShlAdd, [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_lshlrev_b32_e64_dpp", "v.lshlrev.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 280), (&VOP3_DPP8_3C, 280), (&VOP3_DPP16_3A, 280)]).of("v_lshlrev_b32").reads(&[EXEC]),
    op("v_lshlrev_b64", "v.lshlrev.b64", Valu, &[], WI64V_RI32VSCK_RI64VSCK, &[(&VOP2_3A, 31), (&VOP3_3F, 287)]).reads(&[EXEC]),
    op("v_lshlrev_b64_e32", "v.lshlrev.b64", Valu, &[], WI64V_RI32VSCK_RI64VSCK, &[(&VOP2_3A, 31)]).of("v_lshlrev_b64").reads(&[EXEC]),
    op("v_lshlrev_b64_e64", "v.lshlrev.b64", Valu, &[], WI64V_RI32VSCK_RI64VSCK, &[(&VOP3_3F, 287)]).of("v_lshlrev_b64").reads(&[EXEC]),
    op("v_lshrrev_b16", "v.lshrrev.b16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 825)]).reads(&[EXEC]),
    op("v_lshrrev_b16_e64_dpp", "v.lshrrev.b16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 825), (&VOP3_DPP8_3A, 825), (&VOP3_DPP16_3, 825)]).of("v_lshrrev_b16").reads(&[EXEC]),
    op("v_lshrrev_b32", "v.lshrrev.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 25), (&VOP3_3E, 281)]).calc(Shr, [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_lshrrev_b32_dpp", "v.lshrrev.b32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 25), (&VOP2_DPP8_3A, 25), (&VOP2_DPP16_3A, 25)]).of("v_lshrrev_b32").reads(&[EXEC]),
    op("v_lshrrev_b32_e32", "v.lshrrev.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 25)]).of("v_lshrrev_b32").calc(Shr, [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_lshrrev_b32_e64", "v.lshrrev.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 281)]).of("v_lshrrev_b32").calc(Shr, [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_lshrrev_b32_e64_dpp", "v.lshrrev.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 281), (&VOP3_DPP8_3C, 281), (&VOP3_DPP16_3A, 281)]).of("v_lshrrev_b32").reads(&[EXEC]),
    op("v_lshrrev_b64", "v.lshrrev.b64", Valu, &[], WI64V_RI32VSCK_RI64VSCK, &[(&VOP3_3F, 829)]).reads(&[EXEC]),
    op("v_mad_co_i64_i32", "v.mad.co.i64.i32", Valu, &[], WS64V_WI32S_RI32VSCK_RI32VSCK_RS64VSCK, &[(&VOP3SD_5, 767)]).reads(&[EXEC]),
    op("v_mad_co_u64_u32", "v.mad.co.u64.u32", Valu, &[], WI64V_WI32S_RI32VSCK_RI32VSCK_RI64VSCK, &[(&VOP3SD_5, 766)]).reads(&[EXEC]),
    op("v_mad_i16", "v.mad.i16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK_RI16VSCK, &[(&VOP3_4H, 595)]).reads(&[EXEC]),
    op("v_mad_i16_e64_dpp", "v.mad.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC_RI16VSC, &[(&VOP3_DPP8_4N, 595), (&VOP3_DPP8_4O, 595), (&VOP3_DPP16_4G, 595)]).of("v_mad_i16").reads(&[EXEC]),
    op("v_mad_i32_i16", "v.mad.i32.i16", Valu, &[], WI32V_RI16VSCK_RI16VSCK_RI32VSCK, &[(&VOP3_4I, 602)]).reads(&[EXEC]),
    op("v_mad_i32_i16_e64_dpp", "v.mad.i32.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI16V_RI16VSC_RI32VSC, &[(&VOP3_DPP8_4P, 602), (&VOP3_DPP8_4Q, 602), (&VOP3_DPP16_4H, 602)]).of("v_mad_i32_i16").reads(&[EXEC]),
    op("v_mad_i32_i24", "v.mad.i32.i24", Valu, &[], WI32V_RI24VSCK_RI24VSCK_RI32VSCK, &[(&VOP3_4J, 522)]).reads(&[EXEC]),
    op("v_mad_i32_i24_e64_dpp", "v.mad.i32.i24.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI24V_RI24VSC_RI32VSC, &[(&VOP3_DPP8_4R, 522), (&VOP3_DPP8_4S, 522), (&VOP3_DPP16_4I, 522)]).of("v_mad_i32_i24").reads(&[EXEC]),
    op("v_mad_u16", "v.mad.u16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK_RI16VSCK, &[(&VOP3_4H, 577)]).reads(&[EXEC]),
    op("v_mad_u16_e64_dpp", "v.mad.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC_RI16VSC, &[(&VOP3_DPP8_4N, 577), (&VOP3_DPP8_4O, 577), (&VOP3_DPP16_4G, 577)]).of("v_mad_u16").reads(&[EXEC]),
    op("v_mad_u32_u16", "v.mad.u32.u16", Valu, &[], WI32V_RI16VSCK_RI16VSCK_RI32VSCK, &[(&VOP3_4I, 601)]).reads(&[EXEC]),
    op("v_mad_u32_u16_e64_dpp", "v.mad.u32.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI16V_RI16VSC_RI32VSC, &[(&VOP3_DPP8_4P, 601), (&VOP3_DPP8_4Q, 601), (&VOP3_DPP16_4H, 601)]).of("v_mad_u32_u16").reads(&[EXEC]),
    op("v_mad_u32_u24", "v.mad.u32.u24", Valu, &[], WI32V_RI24VSCK_RI24VSCK_RI32VSCK, &[(&VOP3_4J, 523)]).calc(Mul24, [At(1), At(2), At(3)]).reads(&[EXEC]),
    op("v_mad_u32_u24_e64_dpp", "v.mad.u32.u24.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI24V_RI24VSC_RI32VSC, &[(&VOP3_DPP8_4R, 523), (&VOP3_DPP8_4S, 523), (&VOP3_DPP16_4I, 523)]).of("v_mad_u32_u24").reads(&[EXEC]),
    op("v_max3_i16", "v.max3.i16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK_RI16VSCK, &[(&VOP3_4H, 589)]).reads(&[EXEC]),
    op("v_max3_i16_e64_dpp", "v.max3.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC_RI16VSC, &[(&VOP3_DPP8_4N, 589), (&VOP3_DPP8_4O, 589), (&VOP3_DPP16_4G, 589)]).of("v_max3_i16").reads(&[EXEC]),
    op("v_max3_i32", "v.max3.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 541)]).reads(&[EXEC]),
    op("v_max3_i32_e64_dpp", "v.max3.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 541), (&VOP3_DPP8_4A, 541), (&VOP3_DPP16_4, 541)]).of("v_max3_i32").reads(&[EXEC]),
    op("v_max3_num_f16", "v.max3.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 556)]).reads(&[EXEC]),
    op("v_max3_num_f16_e64_dpp", "v.max3.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 556), (&VOP3_DPP8_4K, 556), (&VOP3_DPP16_4E, 556)]).of("v_max3_num_f16").reads(&[EXEC]),
    op("v_max3_num_f32", "v.max3.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 554)]).reads(&[EXEC]),
    op("v_max3_num_f32_e64_dpp", "v.max3.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 554), (&VOP3_DPP8_4G, 554), (&VOP3_DPP16_4C, 554)]).of("v_max3_num_f32").reads(&[EXEC]),
    op("v_max3_u16", "v.max3.u16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK_RI16VSCK, &[(&VOP3_4H, 590)]).reads(&[EXEC]),
    op("v_max3_u16_e64_dpp", "v.max3.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC_RI16VSC, &[(&VOP3_DPP8_4N, 590), (&VOP3_DPP8_4O, 590), (&VOP3_DPP16_4G, 590)]).of("v_max3_u16").reads(&[EXEC]),
    op("v_max3_u32", "v.max3.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 542)]).reads(&[EXEC]),
    op("v_max3_u32_e64_dpp", "v.max3.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 542), (&VOP3_DPP8_4A, 542), (&VOP3_DPP16_4, 542)]).of("v_max3_u32").reads(&[EXEC]),
    op("v_max_i16", "v.max.i16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 778)]).reads(&[EXEC]),
    op("v_max_i16_e64_dpp", "v.max.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 778), (&VOP3_DPP8_3A, 778), (&VOP3_DPP16_3, 778)]).of("v_max_i16").reads(&[EXEC]),
    op("v_max_i32", "v.max.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 18), (&VOP3_3E, 274)]).reads(&[EXEC]),
    op("v_max_i32_dpp", "v.max.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 18), (&VOP2_DPP8_3A, 18), (&VOP2_DPP16_3A, 18)]).of("v_max_i32").reads(&[EXEC]),
    op("v_max_i32_e32", "v.max.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 18)]).of("v_max_i32").reads(&[EXEC]),
    op("v_max_i32_e64", "v.max.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 274)]).of("v_max_i32").reads(&[EXEC]),
    op("v_max_i32_e64_dpp", "v.max.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 274), (&VOP3_DPP8_3C, 274), (&VOP3_DPP16_3A, 274)]).of("v_max_i32").reads(&[EXEC]),
    op("v_max_num_f16", "v.max.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 49), (&VOP3_3, 305)]).reads(&[EXEC]),
    op("v_max_num_f16_dpp", "v.max.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VNM, &[(&VOP2_DPP8_3, 49), (&VOP2_DPP8_3A, 49), (&VOP2_DPP16_3, 49)]).of("v_max_num_f16").reads(&[EXEC]),
    op("v_max_num_f16_e32", "v.max.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 49)]).of("v_max_num_f16").reads(&[EXEC]),
    op("v_max_num_f16_e64", "v.max.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3, 305)]).of("v_max_num_f16").reads(&[EXEC]),
    op("v_max_num_f16_e64_dpp", "v.max.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3L, 305), (&VOP3_DPP8_3M, 305), (&VOP3_DPP16_3F, 305)]).of("v_max_num_f16").reads(&[EXEC]),
    op("v_max_num_f32", "v.max.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 22), (&VOP3_3A, 278)]).reads(&[EXEC]),
    op("v_max_num_f32_dpp", "v.max.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VNM, &[(&VOP2_DPP8_3, 22), (&VOP2_DPP8_3A, 22), (&VOP2_DPP16_3, 22)]).of("v_max_num_f32").reads(&[EXEC]),
    op("v_max_num_f32_e32", "v.max.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 22)]).of("v_max_num_f32").reads(&[EXEC]),
    op("v_max_num_f32_e64", "v.max.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3A, 278)]).of("v_max_num_f32").reads(&[EXEC]),
    op("v_max_num_f32_e64_dpp", "v.max.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3N, 278), (&VOP3_DPP8_3O, 278), (&VOP3_DPP16_3G, 278)]).of("v_max_num_f32").reads(&[EXEC]),
    op("v_max_num_f64", "v.max.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP2_3, 14), (&VOP3_3A, 270)]).reads(&[EXEC]),
    op("v_max_num_f64_e32", "v.max.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP2_3, 14)]).of("v_max_num_f64").reads(&[EXEC]),
    op("v_max_num_f64_e64", "v.max.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_3A, 270)]).of("v_max_num_f64").reads(&[EXEC]),
    op("v_max_u16", "v.max.u16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 777)]).reads(&[EXEC]),
    op("v_max_u16_e64_dpp", "v.max.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 777), (&VOP3_DPP8_3A, 777), (&VOP3_DPP16_3, 777)]).of("v_max_u16").reads(&[EXEC]),
    op("v_max_u32", "v.max.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 20), (&VOP3_3E, 276)]).calc(Max, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_max_u32_dpp", "v.max.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 20), (&VOP2_DPP8_3A, 20), (&VOP2_DPP16_3A, 20)]).of("v_max_u32").reads(&[EXEC]),
    op("v_max_u32_e32", "v.max.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 20)]).of("v_max_u32").calc(Max, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_max_u32_e64", "v.max.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 276)]).of("v_max_u32").calc(Max, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_max_u32_e64_dpp", "v.max.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 276), (&VOP3_DPP8_3C, 276), (&VOP3_DPP16_3A, 276)]).of("v_max_u32").reads(&[EXEC]),
    op("v_maximum3_f16", "v.maximum3.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 560)]).reads(&[EXEC]),
    op("v_maximum3_f16_e64_dpp", "v.maximum3.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 560), (&VOP3_DPP8_4K, 560), (&VOP3_DPP16_4E, 560)]).of("v_maximum3_f16").reads(&[EXEC]),
    op("v_maximum3_f32", "v.maximum3.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 558)]).reads(&[EXEC]),
    op("v_maximum3_f32_e64_dpp", "v.maximum3.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 558), (&VOP3_DPP8_4G, 558), (&VOP3_DPP16_4C, 558)]).of("v_maximum3_f32").reads(&[EXEC]),
    op("v_maximum_f16", "v.maximum.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3, 872)]).reads(&[EXEC]),
    op("v_maximum_f16_e64_dpp", "v.maximum.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3L, 872), (&VOP3_DPP8_3M, 872), (&VOP3_DPP16_3F, 872)]).of("v_maximum_f16").reads(&[EXEC]),
    op("v_maximum_f32", "v.maximum.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3A, 870)]).reads(&[EXEC]),
    op("v_maximum_f32_e64_dpp", "v.maximum.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3N, 870), (&VOP3_DPP8_3O, 870), (&VOP3_DPP16_3G, 870)]).of("v_maximum_f32").reads(&[EXEC]),
    op("v_maximum_f64", "v.maximum.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_3A, 834)]).reads(&[EXEC]),
    op("v_maximumminimum_f16", "v.maximumminimum.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 623)]).reads(&[EXEC]),
    op("v_maximumminimum_f16_e64_dpp", "v.maximumminimum.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 623), (&VOP3_DPP8_4K, 623), (&VOP3_DPP16_4E, 623)]).of("v_maximumminimum_f16").reads(&[EXEC]),
    op("v_maximumminimum_f32", "v.maximumminimum.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 621)]).reads(&[EXEC]),
    op("v_maximumminimum_f32_e64_dpp", "v.maximumminimum.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 621), (&VOP3_DPP8_4G, 621), (&VOP3_DPP16_4C, 621)]).of("v_maximumminimum_f32").reads(&[EXEC]),
    op("v_maxmin_i32", "v.maxmin.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 612)]).reads(&[EXEC]),
    op("v_maxmin_i32_e64_dpp", "v.maxmin.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 612), (&VOP3_DPP8_4A, 612), (&VOP3_DPP16_4, 612)]).of("v_maxmin_i32").reads(&[EXEC]),
    op("v_maxmin_num_f16", "v.maxmin.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 619)]).reads(&[EXEC]),
    op("v_maxmin_num_f16_e64_dpp", "v.maxmin.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 619), (&VOP3_DPP8_4K, 619), (&VOP3_DPP16_4E, 619)]).of("v_maxmin_num_f16").reads(&[EXEC]),
    op("v_maxmin_num_f32", "v.maxmin.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 617)]).reads(&[EXEC]),
    op("v_maxmin_num_f32_e64_dpp", "v.maxmin.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 617), (&VOP3_DPP8_4G, 617), (&VOP3_DPP16_4C, 617)]).of("v_maxmin_num_f32").reads(&[EXEC]),
    op("v_maxmin_u32", "v.maxmin.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 610)]).reads(&[EXEC]),
    op("v_maxmin_u32_e64_dpp", "v.maxmin.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 610), (&VOP3_DPP8_4A, 610), (&VOP3_DPP16_4, 610)]).of("v_maxmin_u32").reads(&[EXEC]),
    op("v_mbcnt_hi_u32_b32", "v.mbcnt.hi.u32.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 800)]).reads(&[EXEC]),
    op("v_mbcnt_hi_u32_b32_e64_dpp", "v.mbcnt.hi.u32.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 800), (&VOP3_DPP8_3C, 800), (&VOP3_DPP16_3A, 800)]).of("v_mbcnt_hi_u32_b32").reads(&[EXEC]),
    op("v_mbcnt_lo_u32_b32", "v.mbcnt.lo.u32.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 799)]).reads(&[EXEC]),
    op("v_mbcnt_lo_u32_b32_e64_dpp", "v.mbcnt.lo.u32.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 799), (&VOP3_DPP8_3C, 799), (&VOP3_DPP16_3A, 799)]).of("v_mbcnt_lo_u32_b32").reads(&[EXEC]),
    op("v_med3_i16", "v.med3.i16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK_RI16VSCK, &[(&VOP3_4H, 592)]).reads(&[EXEC]),
    op("v_med3_i16_e64_dpp", "v.med3.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC_RI16VSC, &[(&VOP3_DPP8_4N, 592), (&VOP3_DPP8_4O, 592), (&VOP3_DPP16_4G, 592)]).of("v_med3_i16").reads(&[EXEC]),
    op("v_med3_i32", "v.med3.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 544)]).reads(&[EXEC]),
    op("v_med3_i32_e64_dpp", "v.med3.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 544), (&VOP3_DPP8_4A, 544), (&VOP3_DPP16_4, 544)]).of("v_med3_i32").reads(&[EXEC]),
    op("v_med3_num_f16", "v.med3.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 562)]).reads(&[EXEC]),
    op("v_med3_num_f16_e64_dpp", "v.med3.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 562), (&VOP3_DPP8_4K, 562), (&VOP3_DPP16_4E, 562)]).of("v_med3_num_f16").reads(&[EXEC]),
    op("v_med3_num_f32", "v.med3.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 561)]).reads(&[EXEC]),
    op("v_med3_num_f32_e64_dpp", "v.med3.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 561), (&VOP3_DPP8_4G, 561), (&VOP3_DPP16_4C, 561)]).of("v_med3_num_f32").reads(&[EXEC]),
    op("v_med3_u16", "v.med3.u16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK_RI16VSCK, &[(&VOP3_4H, 593)]).reads(&[EXEC]),
    op("v_med3_u16_e64_dpp", "v.med3.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC_RI16VSC, &[(&VOP3_DPP8_4N, 593), (&VOP3_DPP8_4O, 593), (&VOP3_DPP16_4G, 593)]).of("v_med3_u16").reads(&[EXEC]),
    op("v_med3_u32", "v.med3.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 545)]).reads(&[EXEC]),
    op("v_med3_u32_e64_dpp", "v.med3.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 545), (&VOP3_DPP8_4A, 545), (&VOP3_DPP16_4, 545)]).of("v_med3_u32").reads(&[EXEC]),
    op("v_min3_i16", "v.min3.i16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK_RI16VSCK, &[(&VOP3_4H, 586)]).reads(&[EXEC]),
    op("v_min3_i16_e64_dpp", "v.min3.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC_RI16VSC, &[(&VOP3_DPP8_4N, 586), (&VOP3_DPP8_4O, 586), (&VOP3_DPP16_4G, 586)]).of("v_min3_i16").reads(&[EXEC]),
    op("v_min3_i32", "v.min3.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 538)]).reads(&[EXEC]),
    op("v_min3_i32_e64_dpp", "v.min3.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 538), (&VOP3_DPP8_4A, 538), (&VOP3_DPP16_4, 538)]).of("v_min3_i32").reads(&[EXEC]),
    op("v_min3_num_f16", "v.min3.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 555)]).reads(&[EXEC]),
    op("v_min3_num_f16_e64_dpp", "v.min3.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 555), (&VOP3_DPP8_4K, 555), (&VOP3_DPP16_4E, 555)]).of("v_min3_num_f16").reads(&[EXEC]),
    op("v_min3_num_f32", "v.min3.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 553)]).reads(&[EXEC]),
    op("v_min3_num_f32_e64_dpp", "v.min3.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 553), (&VOP3_DPP8_4G, 553), (&VOP3_DPP16_4C, 553)]).of("v_min3_num_f32").reads(&[EXEC]),
    op("v_min3_u16", "v.min3.u16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK_RI16VSCK, &[(&VOP3_4H, 587)]).reads(&[EXEC]),
    op("v_min3_u16_e64_dpp", "v.min3.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC_RI16VSC, &[(&VOP3_DPP8_4N, 587), (&VOP3_DPP8_4O, 587), (&VOP3_DPP16_4G, 587)]).of("v_min3_u16").reads(&[EXEC]),
    op("v_min3_u32", "v.min3.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 539)]).reads(&[EXEC]),
    op("v_min3_u32_e64_dpp", "v.min3.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 539), (&VOP3_DPP8_4A, 539), (&VOP3_DPP16_4, 539)]).of("v_min3_u32").reads(&[EXEC]),
    op("v_min_i16", "v.min.i16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 780)]).reads(&[EXEC]),
    op("v_min_i16_e64_dpp", "v.min.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 780), (&VOP3_DPP8_3A, 780), (&VOP3_DPP16_3, 780)]).of("v_min_i16").reads(&[EXEC]),
    op("v_min_i32", "v.min.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 17), (&VOP3_3E, 273)]).reads(&[EXEC]),
    op("v_min_i32_dpp", "v.min.i32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 17), (&VOP2_DPP8_3A, 17), (&VOP2_DPP16_3A, 17)]).of("v_min_i32").reads(&[EXEC]),
    op("v_min_i32_e32", "v.min.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 17)]).of("v_min_i32").reads(&[EXEC]),
    op("v_min_i32_e64", "v.min.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 273)]).of("v_min_i32").reads(&[EXEC]),
    op("v_min_i32_e64_dpp", "v.min.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 273), (&VOP3_DPP8_3C, 273), (&VOP3_DPP16_3A, 273)]).of("v_min_i32").reads(&[EXEC]),
    op("v_min_num_f16", "v.min.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 48), (&VOP3_3, 304)]).reads(&[EXEC]),
    op("v_min_num_f16_dpp", "v.min.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VNM, &[(&VOP2_DPP8_3, 48), (&VOP2_DPP8_3A, 48), (&VOP2_DPP16_3, 48)]).of("v_min_num_f16").reads(&[EXEC]),
    op("v_min_num_f16_e32", "v.min.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 48)]).of("v_min_num_f16").reads(&[EXEC]),
    op("v_min_num_f16_e64", "v.min.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3, 304)]).of("v_min_num_f16").reads(&[EXEC]),
    op("v_min_num_f16_e64_dpp", "v.min.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3L, 304), (&VOP3_DPP8_3M, 304), (&VOP3_DPP16_3F, 304)]).of("v_min_num_f16").reads(&[EXEC]),
    op("v_min_num_f32", "v.min.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 21), (&VOP3_3A, 277)]).reads(&[EXEC]),
    op("v_min_num_f32_dpp", "v.min.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VNM, &[(&VOP2_DPP8_3, 21), (&VOP2_DPP8_3A, 21), (&VOP2_DPP16_3, 21)]).of("v_min_num_f32").reads(&[EXEC]),
    op("v_min_num_f32_e32", "v.min.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 21)]).of("v_min_num_f32").reads(&[EXEC]),
    op("v_min_num_f32_e64", "v.min.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3A, 277)]).of("v_min_num_f32").reads(&[EXEC]),
    op("v_min_num_f32_e64_dpp", "v.min.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3N, 277), (&VOP3_DPP8_3O, 277), (&VOP3_DPP16_3G, 277)]).of("v_min_num_f32").reads(&[EXEC]),
    op("v_min_num_f64", "v.min.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP2_3, 13), (&VOP3_3A, 269)]).reads(&[EXEC]),
    op("v_min_num_f64_e32", "v.min.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP2_3, 13)]).of("v_min_num_f64").reads(&[EXEC]),
    op("v_min_num_f64_e64", "v.min.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_3A, 269)]).of("v_min_num_f64").reads(&[EXEC]),
    op("v_min_u16", "v.min.u16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 779)]).reads(&[EXEC]),
    op("v_min_u16_e64_dpp", "v.min.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 779), (&VOP3_DPP8_3A, 779), (&VOP3_DPP16_3, 779)]).of("v_min_u16").reads(&[EXEC]),
    op("v_min_u32", "v.min.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 19), (&VOP3_3E, 275)]).calc(Min, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_min_u32_dpp", "v.min.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 19), (&VOP2_DPP8_3A, 19), (&VOP2_DPP16_3A, 19)]).of("v_min_u32").reads(&[EXEC]),
    op("v_min_u32_e32", "v.min.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 19)]).of("v_min_u32").calc(Min, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_min_u32_e64", "v.min.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 275)]).of("v_min_u32").calc(Min, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_min_u32_e64_dpp", "v.min.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 275), (&VOP3_DPP8_3C, 275), (&VOP3_DPP16_3A, 275)]).of("v_min_u32").reads(&[EXEC]),
    op("v_minimum3_f16", "v.minimum3.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 559)]).reads(&[EXEC]),
    op("v_minimum3_f16_e64_dpp", "v.minimum3.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 559), (&VOP3_DPP8_4K, 559), (&VOP3_DPP16_4E, 559)]).of("v_minimum3_f16").reads(&[EXEC]),
    op("v_minimum3_f32", "v.minimum3.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 557)]).reads(&[EXEC]),
    op("v_minimum3_f32_e64_dpp", "v.minimum3.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 557), (&VOP3_DPP8_4G, 557), (&VOP3_DPP16_4C, 557)]).of("v_minimum3_f32").reads(&[EXEC]),
    op("v_minimum_f16", "v.minimum.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3, 871)]).reads(&[EXEC]),
    op("v_minimum_f16_e64_dpp", "v.minimum.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3L, 871), (&VOP3_DPP8_3M, 871), (&VOP3_DPP16_3F, 871)]).of("v_minimum_f16").reads(&[EXEC]),
    op("v_minimum_f32", "v.minimum.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3A, 869)]).reads(&[EXEC]),
    op("v_minimum_f32_e64_dpp", "v.minimum.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3N, 869), (&VOP3_DPP8_3O, 869), (&VOP3_DPP16_3G, 869)]).of("v_minimum_f32").reads(&[EXEC]),
    op("v_minimum_f64", "v.minimum.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_3A, 833)]).reads(&[EXEC]),
    op("v_minimummaximum_f16", "v.minimummaximum.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 622)]).reads(&[EXEC]),
    op("v_minimummaximum_f16_e64_dpp", "v.minimummaximum.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 622), (&VOP3_DPP8_4K, 622), (&VOP3_DPP16_4E, 622)]).of("v_minimummaximum_f16").reads(&[EXEC]),
    op("v_minimummaximum_f32", "v.minimummaximum.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 620)]).reads(&[EXEC]),
    op("v_minimummaximum_f32_e64_dpp", "v.minimummaximum.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 620), (&VOP3_DPP8_4G, 620), (&VOP3_DPP16_4C, 620)]).of("v_minimummaximum_f32").reads(&[EXEC]),
    op("v_minmax_i32", "v.minmax.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 613)]).reads(&[EXEC]),
    op("v_minmax_i32_e64_dpp", "v.minmax.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 613), (&VOP3_DPP8_4A, 613), (&VOP3_DPP16_4, 613)]).of("v_minmax_i32").reads(&[EXEC]),
    op("v_minmax_num_f16", "v.minmax.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_4F, 618)]).reads(&[EXEC]),
    op("v_minmax_num_f16_e64_dpp", "v.minmax.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM_RF16VSCNM, &[(&VOP3_DPP8_4J, 618), (&VOP3_DPP8_4K, 618), (&VOP3_DPP16_4E, 618)]).of("v_minmax_num_f16").reads(&[EXEC]),
    op("v_minmax_num_f32", "v.minmax.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 616)]).reads(&[EXEC]),
    op("v_minmax_num_f32_e64_dpp", "v.minmax.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 616), (&VOP3_DPP8_4G, 616), (&VOP3_DPP16_4C, 616)]).of("v_minmax_num_f32").reads(&[EXEC]),
    op("v_minmax_u32", "v.minmax.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 611)]).reads(&[EXEC]),
    op("v_minmax_u32_e64_dpp", "v.minmax.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 611), (&VOP3_DPP8_4A, 611), (&VOP3_DPP16_4, 611)]).of("v_minmax_u32").reads(&[EXEC]),
    op("v_mov_b16", "v.mov.b16", Valu, &[Foreign, Partial], WI16V_RI16VSCKNM, &[(&VOP1_2, 28), (&VOP3_2K, 412)]).reads(&[EXEC]),
    op("v_mov_b16_dpp", "v.mov.b16.dpp", Valu, &[Foreign, CrossLane, Partial, Dpp], WI16V_RI16V, &[(&VOP1_DPP8_2, 28), (&VOP1_DPP8_2A, 28), (&VOP1_DPP16_2, 28)]).of("v_mov_b16").reads(&[EXEC]),
    op("v_mov_b16_e32", "v.mov.b16", Valu, &[Foreign, Partial], WI16V_RI16VSCKNM, &[(&VOP1_2, 28)]).of("v_mov_b16").reads(&[EXEC]),
    op("v_mov_b16_e64", "v.mov.b16", Valu, &[Foreign, Partial], WI16V_RI16VSCKNM, &[(&VOP3_2K, 412)]).of("v_mov_b16").reads(&[EXEC]),
    op("v_mov_b16_e64_dpp", "v.mov.b16.e64.dpp", Valu, &[Foreign, CrossLane, Partial, Dpp], WI16V_RI16V, &[(&VOP3_DPP8_2V, 412), (&VOP3_DPP8_2W, 412), (&VOP3_DPP16_2K, 412)]).of("v_mov_b16").reads(&[EXEC]),
    op("v_mov_b32", "v.mov.b32", Valu, &[], WI32V_RI32VSCKNM, &[(&VOP1_2, 1), (&VOP3_2L, 385)]).calc(Copy, [At(1), Just(0), Just(0)]).reads(&[EXEC]),
    op("v_mov_b32_dpp", "v.mov.b32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP1_DPP8_2, 1), (&VOP1_DPP8_2A, 1), (&VOP1_DPP16_2, 1)]).of("v_mov_b32").reads(&[EXEC]),
    op("v_mov_b32_e32", "v.mov.b32", Valu, &[], WI32V_RI32VSCKNM, &[(&VOP1_2, 1)]).of("v_mov_b32").calc(Copy, [At(1), Just(0), Just(0)]).reads(&[EXEC]),
    op("v_mov_b32_e64", "v.mov.b32", Valu, &[], WI32V_RI32VSCKNM, &[(&VOP3_2L, 385)]).of("v_mov_b32").calc(Copy, [At(1), Just(0), Just(0)]).reads(&[EXEC]),
    op("v_mov_b32_e64_dpp", "v.mov.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP3_DPP8_2, 385), (&VOP3_DPP8_2A, 385), (&VOP3_DPP16_2, 385)]).of("v_mov_b32").reads(&[EXEC]),
    op("v_movreld_b32", "v.movreld.b32", Valu, &[Foreign], WI32V_RI32VSCK, &[(&VOP1_2, 66), (&VOP3_2, 450)]).reads(&[EXEC, M0]),
    op("v_movreld_b32_dpp", "v.movreld.b32.dpp", Valu, &[Foreign, CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP1_DPP8_2, 66), (&VOP1_DPP8_2A, 66), (&VOP1_DPP16_2, 66)]).of("v_movreld_b32").reads(&[EXEC, M0]),
    op("v_movreld_b32_e32", "v.movreld.b32", Valu, &[Foreign], WI32V_RI32VSCK, &[(&VOP1_2, 66)]).of("v_movreld_b32").reads(&[EXEC, M0]),
    op("v_movreld_b32_e64", "v.movreld.b32", Valu, &[Foreign], WI32V_RI32VSCK, &[(&VOP3_2, 450)]).of("v_movreld_b32").reads(&[EXEC, M0]),
    op("v_movreld_b32_e64_dpp", "v.movreld.b32.e64.dpp", Valu, &[Foreign, CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP3_DPP8_2, 450), (&VOP3_DPP8_2A, 450), (&VOP3_DPP16_2, 450)]).of("v_movreld_b32").reads(&[EXEC, M0]),
    op("v_movrels_b32", "v.movrels.b32", Valu, &[Foreign], WI32V_RI32V, &[(&VOP1_2, 67), (&VOP3_2, 451)]).reads(&[EXEC, M0]),
    op("v_movrels_b32_dpp", "v.movrels.b32.dpp", Valu, &[Foreign, CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP1_DPP8_2, 67), (&VOP1_DPP8_2A, 67), (&VOP1_DPP16_2, 67)]).of("v_movrels_b32").reads(&[EXEC, M0]),
    op("v_movrels_b32_e32", "v.movrels.b32", Valu, &[Foreign], WI32V_RI32V, &[(&VOP1_2, 67)]).of("v_movrels_b32").reads(&[EXEC, M0]),
    op("v_movrels_b32_e64", "v.movrels.b32", Valu, &[Foreign], WI32V_RI32V, &[(&VOP3_2, 451)]).of("v_movrels_b32").reads(&[EXEC, M0]),
    op("v_movrels_b32_e64_dpp", "v.movrels.b32.e64.dpp", Valu, &[Foreign, CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP3_DPP8_2, 451), (&VOP3_DPP8_2A, 451), (&VOP3_DPP16_2, 451)]).of("v_movrels_b32").reads(&[EXEC, M0]),
    op("v_movrelsd_2_b32", "v.movrelsd.2.b32", Valu, &[Foreign], WI32V_RI32V, &[(&VOP1_2, 72), (&VOP3_2, 456)]).reads(&[EXEC, M0]),
    op("v_movrelsd_2_b32_dpp", "v.movrelsd.2.b32.dpp", Valu, &[Foreign, CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP1_DPP8_2, 72), (&VOP1_DPP8_2A, 72), (&VOP1_DPP16_2, 72)]).of("v_movrelsd_2_b32").reads(&[EXEC, M0]),
    op("v_movrelsd_2_b32_e32", "v.movrelsd.2.b32", Valu, &[Foreign], WI32V_RI32V, &[(&VOP1_2, 72)]).of("v_movrelsd_2_b32").reads(&[EXEC, M0]),
    op("v_movrelsd_2_b32_e64", "v.movrelsd.2.b32", Valu, &[Foreign], WI32V_RI32V, &[(&VOP3_2, 456)]).of("v_movrelsd_2_b32").reads(&[EXEC, M0]),
    op("v_movrelsd_2_b32_e64_dpp", "v.movrelsd.2.b32.e64.dpp", Valu, &[Foreign, CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP3_DPP8_2, 456), (&VOP3_DPP8_2A, 456), (&VOP3_DPP16_2, 456)]).of("v_movrelsd_2_b32").reads(&[EXEC, M0]),
    op("v_movrelsd_b32", "v.movrelsd.b32", Valu, &[Foreign], WI32V_RI32V, &[(&VOP1_2, 68), (&VOP3_2, 452)]).reads(&[EXEC, M0]),
    op("v_movrelsd_b32_dpp", "v.movrelsd.b32.dpp", Valu, &[Foreign, CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP1_DPP8_2, 68), (&VOP1_DPP8_2A, 68), (&VOP1_DPP16_2, 68)]).of("v_movrelsd_b32").reads(&[EXEC, M0]),
    op("v_movrelsd_b32_e32", "v.movrelsd.b32", Valu, &[Foreign], WI32V_RI32V, &[(&VOP1_2, 68)]).of("v_movrelsd_b32").reads(&[EXEC, M0]),
    op("v_movrelsd_b32_e64", "v.movrelsd.b32", Valu, &[Foreign], WI32V_RI32V, &[(&VOP3_2, 452)]).of("v_movrelsd_b32").reads(&[EXEC, M0]),
    op("v_movrelsd_b32_e64_dpp", "v.movrelsd.b32.e64.dpp", Valu, &[Foreign, CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP3_DPP8_2, 452), (&VOP3_DPP8_2A, 452), (&VOP3_DPP16_2, 452)]).of("v_movrelsd_b32").reads(&[EXEC, M0]),
    op("v_mqsad_pk_u16_u8", "v.mqsad.pk.u16.u8", Valu, &[], WI64V_RI64VSCK_RI32VSCK_RI64VSCK, &[(&VOP3_4J, 571)]).reads(&[EXEC]),
    op("v_mqsad_u32_u8", "v.mqsad.u32.u8", Valu, &[], WI128V_RI64VSCK_RI32VSCK_RI128V, &[(&VOP3_4J, 573)]).reads(&[EXEC]),
    op("v_msad_u8", "v.msad.u8", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4J, 569)]).reads(&[EXEC]),
    op("v_msad_u8_e64_dpp", "v.msad.u8.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4R, 569), (&VOP3_DPP8_4S, 569), (&VOP3_DPP16_4I, 569)]).of("v_msad_u8").reads(&[EXEC]),
    op("v_mul_dx9_zero_f32", "v.mul.dx9.zero.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 7), (&VOP3_3A, 263)]).reads(&[EXEC]),
    op("v_mul_dx9_zero_f32_dpp", "v.mul.dx9.zero.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VNM, &[(&VOP2_DPP8_3, 7), (&VOP2_DPP8_3A, 7), (&VOP2_DPP16_3, 7)]).of("v_mul_dx9_zero_f32").reads(&[EXEC]),
    op("v_mul_dx9_zero_f32_e32", "v.mul.dx9.zero.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 7)]).of("v_mul_dx9_zero_f32").reads(&[EXEC]),
    op("v_mul_dx9_zero_f32_e64", "v.mul.dx9.zero.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3A, 263)]).of("v_mul_dx9_zero_f32").reads(&[EXEC]),
    op("v_mul_dx9_zero_f32_e64_dpp", "v.mul.dx9.zero.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3N, 263), (&VOP3_DPP8_3O, 263), (&VOP3_DPP16_3G, 263)]).of("v_mul_dx9_zero_f32").reads(&[EXEC]),
    op("v_mul_f16", "v.mul.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 53), (&VOP3_3, 309)]).reads(&[EXEC]),
    op("v_mul_f16_dpp", "v.mul.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VNM, &[(&VOP2_DPP8_3, 53), (&VOP2_DPP8_3A, 53), (&VOP2_DPP16_3, 53)]).of("v_mul_f16").reads(&[EXEC]),
    op("v_mul_f16_e32", "v.mul.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 53)]).of("v_mul_f16").reads(&[EXEC]),
    op("v_mul_f16_e64", "v.mul.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3, 309)]).of("v_mul_f16").reads(&[EXEC]),
    op("v_mul_f16_e64_dpp", "v.mul.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3L, 309), (&VOP3_DPP8_3M, 309), (&VOP3_DPP16_3F, 309)]).of("v_mul_f16").reads(&[EXEC]),
    op("v_mul_f32", "v.mul.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 8), (&VOP3_3A, 264)]).reads(&[EXEC]),
    op("v_mul_f32_dpp", "v.mul.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VNM, &[(&VOP2_DPP8_3, 8), (&VOP2_DPP8_3A, 8), (&VOP2_DPP16_3, 8)]).of("v_mul_f32").reads(&[EXEC]),
    op("v_mul_f32_e32", "v.mul.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 8)]).of("v_mul_f32").reads(&[EXEC]),
    op("v_mul_f32_e64", "v.mul.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3A, 264)]).of("v_mul_f32").reads(&[EXEC]),
    op("v_mul_f32_e64_dpp", "v.mul.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3N, 264), (&VOP3_DPP8_3O, 264), (&VOP3_DPP16_3G, 264)]).of("v_mul_f32").reads(&[EXEC]),
    op("v_mul_f64", "v.mul.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP2_3, 6), (&VOP3_3A, 262)]).reads(&[EXEC]),
    op("v_mul_f64_e32", "v.mul.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP2_3, 6)]).of("v_mul_f64").reads(&[EXEC]),
    op("v_mul_f64_e64", "v.mul.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RF64VSCKNM, &[(&VOP3_3A, 262)]).of("v_mul_f64").reads(&[EXEC]),
    op("v_mul_hi_i32", "v.mul.hi.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 814)]).reads(&[EXEC]),
    op("v_mul_hi_i32_i24", "v.mul.hi.i32.i24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 10), (&VOP3_3E, 266)]).reads(&[EXEC]),
    op("v_mul_hi_i32_i24_dpp", "v.mul.hi.i32.i24.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 10), (&VOP2_DPP8_3A, 10), (&VOP2_DPP16_3A, 10)]).of("v_mul_hi_i32_i24").reads(&[EXEC]),
    op("v_mul_hi_i32_i24_e32", "v.mul.hi.i32.i24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 10)]).of("v_mul_hi_i32_i24").reads(&[EXEC]),
    op("v_mul_hi_i32_i24_e64", "v.mul.hi.i32.i24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 266)]).of("v_mul_hi_i32_i24").reads(&[EXEC]),
    op("v_mul_hi_i32_i24_e64_dpp", "v.mul.hi.i32.i24.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 266), (&VOP3_DPP8_3C, 266), (&VOP3_DPP16_3A, 266)]).of("v_mul_hi_i32_i24").reads(&[EXEC]),
    op("v_mul_hi_u32", "v.mul.hi.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 813)]).reads(&[EXEC]),
    op("v_mul_hi_u32_u24", "v.mul.hi.u32.u24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 12), (&VOP3_3E, 268)]).reads(&[EXEC]),
    op("v_mul_hi_u32_u24_dpp", "v.mul.hi.u32.u24.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 12), (&VOP2_DPP8_3A, 12), (&VOP2_DPP16_3A, 12)]).of("v_mul_hi_u32_u24").reads(&[EXEC]),
    op("v_mul_hi_u32_u24_e32", "v.mul.hi.u32.u24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 12)]).of("v_mul_hi_u32_u24").reads(&[EXEC]),
    op("v_mul_hi_u32_u24_e64", "v.mul.hi.u32.u24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 268)]).of("v_mul_hi_u32_u24").reads(&[EXEC]),
    op("v_mul_hi_u32_u24_e64_dpp", "v.mul.hi.u32.u24.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 268), (&VOP3_DPP8_3C, 268), (&VOP3_DPP16_3A, 268)]).of("v_mul_hi_u32_u24").reads(&[EXEC]),
    op("v_mul_i32_i24", "v.mul.i32.i24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 9), (&VOP3_3C, 265)]).reads(&[EXEC]),
    op("v_mul_i32_i24_dpp", "v.mul.i32.i24.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 9), (&VOP2_DPP8_3A, 9), (&VOP2_DPP16_3A, 9)]).of("v_mul_i32_i24").reads(&[EXEC]),
    op("v_mul_i32_i24_e32", "v.mul.i32.i24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 9)]).of("v_mul_i32_i24").reads(&[EXEC]),
    op("v_mul_i32_i24_e64", "v.mul.i32.i24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3C, 265)]).of("v_mul_i32_i24").reads(&[EXEC]),
    op("v_mul_i32_i24_e64_dpp", "v.mul.i32.i24.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3P, 265), (&VOP3_DPP8_3Q, 265), (&VOP3_DPP16_3H, 265)]).of("v_mul_i32_i24").reads(&[EXEC]),
    op("v_mul_lo_u16", "v.mul.lo.u16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 773)]).reads(&[EXEC]),
    op("v_mul_lo_u16_e64_dpp", "v.mul.lo.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 773), (&VOP3_DPP8_3A, 773), (&VOP3_DPP16_3, 773)]).of("v_mul_lo_u16").reads(&[EXEC]),
    op("v_mul_lo_u32", "v.mul.lo.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 812)]).calc(Mul, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_mul_u32_u24", "v.mul.u32.u24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 11), (&VOP3_3C, 267)]).calc(Mul24, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_mul_u32_u24_dpp", "v.mul.u32.u24.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 11), (&VOP2_DPP8_3A, 11), (&VOP2_DPP16_3A, 11)]).of("v_mul_u32_u24").reads(&[EXEC]),
    op("v_mul_u32_u24_e32", "v.mul.u32.u24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 11)]).of("v_mul_u32_u24").calc(Mul24, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_mul_u32_u24_e64", "v.mul.u32.u24", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3C, 267)]).of("v_mul_u32_u24").calc(Mul24, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_mul_u32_u24_e64_dpp", "v.mul.u32.u24.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3P, 267), (&VOP3_DPP8_3Q, 267), (&VOP3_DPP16_3H, 267)]).of("v_mul_u32_u24").reads(&[EXEC]),
    op("v_mullit_f32", "v.mullit.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_4D, 536)]).reads(&[EXEC]),
    op("v_mullit_f32_e64_dpp", "v.mullit.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM_RF32VSCNM, &[(&VOP3_DPP8_4F, 536), (&VOP3_DPP8_4G, 536), (&VOP3_DPP16_4C, 536)]).of("v_mullit_f32").reads(&[EXEC]),
    op("v_nop", "v.nop", Valu, &[Nop], &[], &[(&VOP1_0, 0), (&VOP3_0, 384)]),
    op("v_nop_e32", "v.nop", Valu, &[Nop], &[], &[(&VOP1_0, 0)]).of("v_nop"),
    op("v_nop_e64", "v.nop", Valu, &[Nop], &[], &[(&VOP3_0, 384)]).of("v_nop"),
    op("v_not_b16", "v.not.b16", Valu, &[Partial], WI16V_RI16VSCK, &[(&VOP1_2, 105), (&VOP3_2M, 489)]).reads(&[EXEC]),
    op("v_not_b16_dpp", "v.not.b16.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V, &[(&VOP1_DPP8_2, 105), (&VOP1_DPP8_2A, 105), (&VOP1_DPP16_2, 105)]).of("v_not_b16").reads(&[EXEC]),
    op("v_not_b16_e32", "v.not.b16", Valu, &[Partial], WI16V_RI16VSCK, &[(&VOP1_2, 105)]).of("v_not_b16").reads(&[EXEC]),
    op("v_not_b16_e64", "v.not.b16", Valu, &[Partial], WI16V_RI16VSCK, &[(&VOP3_2M, 489)]).of("v_not_b16").reads(&[EXEC]),
    op("v_not_b16_e64_dpp", "v.not.b16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V, &[(&VOP3_DPP8_2V, 489), (&VOP3_DPP8_2W, 489), (&VOP3_DPP16_2K, 489)]).of("v_not_b16").reads(&[EXEC]),
    op("v_not_b32", "v.not.b32", Valu, &[], WI32V_RI32VSCK, &[(&VOP1_2, 55), (&VOP3_2, 439)]).reads(&[EXEC]),
    op("v_not_b32_dpp", "v.not.b32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP1_DPP8_2, 55), (&VOP1_DPP8_2A, 55), (&VOP1_DPP16_2, 55)]).of("v_not_b32").reads(&[EXEC]),
    op("v_not_b32_e32", "v.not.b32", Valu, &[], WI32V_RI32VSCK, &[(&VOP1_2, 55)]).of("v_not_b32").reads(&[EXEC]),
    op("v_not_b32_e64", "v.not.b32", Valu, &[], WI32V_RI32VSCK, &[(&VOP3_2, 439)]).of("v_not_b32").reads(&[EXEC]),
    op("v_not_b32_e64_dpp", "v.not.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V, &[(&VOP3_DPP8_2, 439), (&VOP3_DPP8_2A, 439), (&VOP3_DPP16_2, 439)]).of("v_not_b32").reads(&[EXEC]),
    op("v_or3_b32", "v.or3.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 600)]).calc(Or, [At(1), At(2), At(3)]).reads(&[EXEC]),
    op("v_or3_b32_e64_dpp", "v.or3.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 600), (&VOP3_DPP8_4A, 600), (&VOP3_DPP16_4, 600)]).of("v_or3_b32").reads(&[EXEC]),
    op("v_or_b16", "v.or.b16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 867)]).reads(&[EXEC]),
    op("v_or_b16_e64_dpp", "v.or.b16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 867), (&VOP3_DPP8_3A, 867), (&VOP3_DPP16_3, 867)]).of("v_or_b16").reads(&[EXEC]),
    op("v_or_b32", "v.or.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 28), (&VOP3_3E, 284)]).calc(Or, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_or_b32_dpp", "v.or.b32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 28), (&VOP2_DPP8_3A, 28), (&VOP2_DPP16_3A, 28)]).of("v_or_b32").reads(&[EXEC]),
    op("v_or_b32_e32", "v.or.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 28)]).of("v_or_b32").calc(Or, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_or_b32_e64", "v.or.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 284)]).of("v_or_b32").calc(Or, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_or_b32_e64_dpp", "v.or.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 284), (&VOP3_DPP8_3C, 284), (&VOP3_DPP16_3A, 284)]).of("v_or_b32").reads(&[EXEC]),
    op("v_pack_b32_f16", "v.pack.b32.f16", Valu, &[], WI32V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3I, 785)]).reads(&[EXEC]),
    op("v_pack_b32_f16_e64_dpp", "v.pack.b32.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3H, 785), (&VOP3_DPP8_3I, 785), (&VOP3_DPP16_3D, 785)]).of("v_pack_b32_f16").reads(&[EXEC]),
    op("v_perm_b32", "v.perm.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 580)]).reads(&[EXEC]),
    op("v_perm_b32_e64_dpp", "v.perm.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 580), (&VOP3_DPP8_4A, 580), (&VOP3_DPP16_4, 580)]).of("v_perm_b32").reads(&[EXEC]),
    op("v_permlane16_b32", "v.permlane16.b32", Valu, &[CrossLane, Partial, Permlane], WI32V_RI32V_RI32SCK_RI32SCK, &[(&VOP3_4K, 603)]).reads(&[EXEC]),
    op("v_permlane16_var_b32", "v.permlane16.var.b32", Valu, &[CrossLane, Partial, Permlane], WI32V_RI32V_RI32V, &[(&VOP3_3E, 783)]).reads(&[EXEC]),
    op("v_permlane64_b32", "v.permlane64.b32", Valu, &[CrossLane, Permlane], WI32V_RI32V, &[(&VOP1_2, 103)]).reads(&[EXEC]),
    op("v_permlanex16_b32", "v.permlanex16.b32", Valu, &[CrossLane, Partial, Permlane], WI32V_RI32V_RI32SCK_RI32SCK, &[(&VOP3_4K, 604)]).reads(&[EXEC]),
    op("v_permlanex16_var_b32", "v.permlanex16.var.b32", Valu, &[CrossLane, Partial, Permlane], WI32V_RI32V_RI32V, &[(&VOP3_3E, 784)]).reads(&[EXEC]),
    op("v_pipeflush", "v.pipeflush", Valu, &[Foreign], &[], &[(&VOP1_0, 27), (&VOP3_0, 411)]),
    op("v_pipeflush_e32", "v.pipeflush", Valu, &[Foreign], &[], &[(&VOP1_0, 27)]).of("v_pipeflush"),
    op("v_pipeflush_e64", "v.pipeflush", Valu, &[Foreign], &[], &[(&VOP3_0, 411)]).of("v_pipeflush"),
    op("v_pk_add_f16", "v.pk.add.f16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 15)]).reads(&[EXEC]),
    op("v_pk_add_i16", "v.pk.add.i16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 2)]).reads(&[EXEC]),
    op("v_pk_add_u16", "v.pk.add.u16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 10)]).reads(&[EXEC]),
    op("v_pk_ashrrev_i16", "v.pk.ashrrev.i16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 6)]).reads(&[EXEC]),
    op("v_pk_fma_f16", "v.pk.fma.f16", Valu, &[], WP32V_RP32VSCK_RP32VSCK_RP32VSCK, &[(&VOP3P_4, 14)]).reads(&[EXEC]),
    op("v_pk_fmac_f16", "v.pk.fmac.f16", Valu, &[], RWP32V_RP32VSNM_RP32VNM, &[(&VOP2_3, 60)]).reads(&[EXEC]),
    op("v_pk_lshlrev_b16", "v.pk.lshlrev.b16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 4)]).reads(&[EXEC]),
    op("v_pk_lshrrev_b16", "v.pk.lshrrev.b16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 5)]).reads(&[EXEC]),
    op("v_pk_mad_i16", "v.pk.mad.i16", Valu, &[], WP32V_RP32VSCK_RP32VSCK_RP32VSCK, &[(&VOP3P_4, 0)]).reads(&[EXEC]),
    op("v_pk_mad_u16", "v.pk.mad.u16", Valu, &[], WP32V_RP32VSCK_RP32VSCK_RP32VSCK, &[(&VOP3P_4, 9)]).reads(&[EXEC]),
    op("v_pk_max_i16", "v.pk.max.i16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 7)]).reads(&[EXEC]),
    op("v_pk_max_num_f16", "v.pk.max.f16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 28)]).reads(&[EXEC]),
    op("v_pk_max_u16", "v.pk.max.u16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 12)]).reads(&[EXEC]),
    op("v_pk_maximum_f16", "v.pk.maximum.f16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 30)]).reads(&[EXEC]),
    op("v_pk_min_i16", "v.pk.min.i16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 8)]).reads(&[EXEC]),
    op("v_pk_min_num_f16", "v.pk.min.f16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 27)]).reads(&[EXEC]),
    op("v_pk_min_u16", "v.pk.min.u16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 13)]).reads(&[EXEC]),
    op("v_pk_minimum_f16", "v.pk.minimum.f16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 29)]).reads(&[EXEC]),
    op("v_pk_mul_f16", "v.pk.mul.f16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 16)]).reads(&[EXEC]),
    op("v_pk_mul_lo_u16", "v.pk.mul.lo.u16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 1)]).reads(&[EXEC]),
    op("v_pk_sub_i16", "v.pk.sub.i16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 3)]).reads(&[EXEC]),
    op("v_pk_sub_u16", "v.pk.sub.u16", Valu, &[], WP32V_RP32VSCK_RP32VSCK, &[(&VOP3P_3, 11)]).reads(&[EXEC]),
    op("v_qsad_pk_u16_u8", "v.qsad.pk.u16.u8", Valu, &[], WI64V_RI64VSCK_RI32VSCK_RI64VSCK, &[(&VOP3_4J, 570)]).reads(&[EXEC]),
    op("v_rcp_f16", "v.rcp.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 84), (&VOP3_2A, 468)]).reads(&[EXEC]),
    op("v_rcp_f16_dpp", "v.rcp.f16.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 84), (&VOP1_DPP8_2A, 84), (&VOP1_DPP16_2A, 84)]).of("v_rcp_f16").reads(&[EXEC]),
    op("v_rcp_f16_e32", "v.rcp.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 84)]).of("v_rcp_f16").reads(&[EXEC]),
    op("v_rcp_f16_e64", "v.rcp.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 468)]).of("v_rcp_f16").reads(&[EXEC]),
    op("v_rcp_f16_e64_dpp", "v.rcp.f16.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 468), (&VOP3_DPP8_2C, 468), (&VOP3_DPP16_2A, 468)]).of("v_rcp_f16").reads(&[EXEC]),
    op("v_rcp_f32", "v.rcp.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 42), (&VOP3_2B, 426)]).reads(&[EXEC]),
    op("v_rcp_f32_dpp", "v.rcp.f32.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 42), (&VOP1_DPP8_2A, 42), (&VOP1_DPP16_2A, 42)]).of("v_rcp_f32").reads(&[EXEC]),
    op("v_rcp_f32_e32", "v.rcp.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 42)]).of("v_rcp_f32").reads(&[EXEC]),
    op("v_rcp_f32_e64", "v.rcp.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP3_2B, 426)]).of("v_rcp_f32").reads(&[EXEC]),
    op("v_rcp_f32_e64_dpp", "v.rcp.f32.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 426), (&VOP3_DPP8_2E, 426), (&VOP3_DPP16_2B, 426)]).of("v_rcp_f32").reads(&[EXEC]),
    op("v_rcp_f64", "v.rcp.f64", Valu, &[NoClause, Trans], WF64V_RF64VSCKNM, &[(&VOP1_2, 47), (&VOP3_2B, 431)]).reads(&[EXEC]),
    op("v_rcp_f64_e32", "v.rcp.f64", Valu, &[NoClause, Trans], WF64V_RF64VSCKNM, &[(&VOP1_2, 47)]).of("v_rcp_f64").reads(&[EXEC]),
    op("v_rcp_f64_e64", "v.rcp.f64", Valu, &[NoClause, Trans], WF64V_RF64VSCKNM, &[(&VOP3_2B, 431)]).of("v_rcp_f64").reads(&[EXEC]),
    op("v_rcp_iflag_f32", "v.rcp.iflag.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 43), (&VOP3_2B, 427)]).reads(&[EXEC]),
    op("v_rcp_iflag_f32_dpp", "v.rcp.iflag.f32.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 43), (&VOP1_DPP8_2A, 43), (&VOP1_DPP16_2A, 43)]).of("v_rcp_iflag_f32").reads(&[EXEC]),
    op("v_rcp_iflag_f32_e32", "v.rcp.iflag.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 43)]).of("v_rcp_iflag_f32").reads(&[EXEC]),
    op("v_rcp_iflag_f32_e64", "v.rcp.iflag.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP3_2B, 427)]).of("v_rcp_iflag_f32").reads(&[EXEC]),
    op("v_rcp_iflag_f32_e64_dpp", "v.rcp.iflag.f32.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 427), (&VOP3_DPP8_2E, 427), (&VOP3_DPP16_2B, 427)]).of("v_rcp_iflag_f32").reads(&[EXEC]),
    op("v_readfirstlane_b32", "v.readfirstlane.b32", Valu, &[Lane], WI32S_RI32V, &[(&VOP1_SDST_2, 2), (&VOP3_SDST_2E, 386)]).calc(First, [At(1), Just(0), Just(0)]).reads(&[EXEC]),
    op("v_readfirstlane_b32_e32", "v.readfirstlane.b32", Valu, &[Lane], WI32S_RI32V, &[(&VOP1_SDST_2, 2)]).of("v_readfirstlane_b32").calc(First, [At(1), Just(0), Just(0)]).reads(&[EXEC]),
    op("v_readfirstlane_b32_e64", "v.readfirstlane.b32", Valu, &[Lane], WI32S_RI32V, &[(&VOP3_SDST_2E, 386)]).of("v_readfirstlane_b32").calc(First, [At(1), Just(0), Just(0)]).reads(&[EXEC]),
    op("v_readlane_b32", "v.readlane.b32", Valu, &[CrossLane, Lane], WI32S_RI32V_RI32S0C, &[(&VOP3_SDST_3D, 864)]),
    op("v_rndne_f16", "v.rndne.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 94), (&VOP3_2A, 478)]).reads(&[EXEC]),
    op("v_rndne_f16_dpp", "v.rndne.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 94), (&VOP1_DPP8_2A, 94), (&VOP1_DPP16_2A, 94)]).of("v_rndne_f16").reads(&[EXEC]),
    op("v_rndne_f16_e32", "v.rndne.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 94)]).of("v_rndne_f16").reads(&[EXEC]),
    op("v_rndne_f16_e64", "v.rndne.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 478)]).of("v_rndne_f16").reads(&[EXEC]),
    op("v_rndne_f16_e64_dpp", "v.rndne.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 478), (&VOP3_DPP8_2C, 478), (&VOP3_DPP16_2A, 478)]).of("v_rndne_f16").reads(&[EXEC]),
    op("v_rndne_f32", "v.rndne.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 35), (&VOP3_2B, 419)]).reads(&[EXEC]),
    op("v_rndne_f32_dpp", "v.rndne.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 35), (&VOP1_DPP8_2A, 35), (&VOP1_DPP16_2A, 35)]).of("v_rndne_f32").reads(&[EXEC]),
    op("v_rndne_f32_e32", "v.rndne.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 35)]).of("v_rndne_f32").reads(&[EXEC]),
    op("v_rndne_f32_e64", "v.rndne.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP3_2B, 419)]).of("v_rndne_f32").reads(&[EXEC]),
    op("v_rndne_f32_e64_dpp", "v.rndne.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 419), (&VOP3_DPP8_2E, 419), (&VOP3_DPP16_2B, 419)]).of("v_rndne_f32").reads(&[EXEC]),
    op("v_rndne_f64", "v.rndne.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 25), (&VOP3_2B, 409)]).reads(&[EXEC]),
    op("v_rndne_f64_e32", "v.rndne.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 25)]).of("v_rndne_f64").reads(&[EXEC]),
    op("v_rndne_f64_e64", "v.rndne.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP3_2B, 409)]).of("v_rndne_f64").reads(&[EXEC]),
    op("v_rsq_f16", "v.rsq.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 86), (&VOP3_2A, 470)]).reads(&[EXEC]),
    op("v_rsq_f16_dpp", "v.rsq.f16.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 86), (&VOP1_DPP8_2A, 86), (&VOP1_DPP16_2A, 86)]).of("v_rsq_f16").reads(&[EXEC]),
    op("v_rsq_f16_e32", "v.rsq.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 86)]).of("v_rsq_f16").reads(&[EXEC]),
    op("v_rsq_f16_e64", "v.rsq.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 470)]).of("v_rsq_f16").reads(&[EXEC]),
    op("v_rsq_f16_e64_dpp", "v.rsq.f16.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 470), (&VOP3_DPP8_2C, 470), (&VOP3_DPP16_2A, 470)]).of("v_rsq_f16").reads(&[EXEC]),
    op("v_rsq_f32", "v.rsq.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 46), (&VOP3_2B, 430)]).reads(&[EXEC]),
    op("v_rsq_f32_dpp", "v.rsq.f32.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 46), (&VOP1_DPP8_2A, 46), (&VOP1_DPP16_2A, 46)]).of("v_rsq_f32").reads(&[EXEC]),
    op("v_rsq_f32_e32", "v.rsq.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 46)]).of("v_rsq_f32").reads(&[EXEC]),
    op("v_rsq_f32_e64", "v.rsq.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP3_2B, 430)]).of("v_rsq_f32").reads(&[EXEC]),
    op("v_rsq_f32_e64_dpp", "v.rsq.f32.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 430), (&VOP3_DPP8_2E, 430), (&VOP3_DPP16_2B, 430)]).of("v_rsq_f32").reads(&[EXEC]),
    op("v_rsq_f64", "v.rsq.f64", Valu, &[NoClause, Trans], WF64V_RF64VSCKNM, &[(&VOP1_2, 49), (&VOP3_2B, 433)]).reads(&[EXEC]),
    op("v_rsq_f64_e32", "v.rsq.f64", Valu, &[NoClause, Trans], WF64V_RF64VSCKNM, &[(&VOP1_2, 49)]).of("v_rsq_f64").reads(&[EXEC]),
    op("v_rsq_f64_e64", "v.rsq.f64", Valu, &[NoClause, Trans], WF64V_RF64VSCKNM, &[(&VOP3_2B, 433)]).of("v_rsq_f64").reads(&[EXEC]),
    op("v_s_exp_f16", "v.s.exp.f16", Valu, &[ScalarTrans], WP32S_RF16SKNM, &[(&VOP3_SDST_2F, 641)]).reads(&[EXEC]),
    op("v_s_exp_f32", "v.s.exp.f32", Valu, &[ScalarTrans], WF32S_RF32SCKNM, &[(&VOP3_SDST_2G, 640)]).reads(&[EXEC]),
    op("v_s_log_f16", "v.s.log.f16", Valu, &[ScalarTrans], WP32S_RF16SKNM, &[(&VOP3_SDST_2F, 643)]).reads(&[EXEC]),
    op("v_s_log_f32", "v.s.log.f32", Valu, &[ScalarTrans], WF32S_RF32SCKNM, &[(&VOP3_SDST_2G, 642)]).reads(&[EXEC]),
    op("v_s_rcp_f16", "v.s.rcp.f16", Valu, &[ScalarTrans], WP32S_RF16SKNM, &[(&VOP3_SDST_2F, 645)]).reads(&[EXEC]),
    op("v_s_rcp_f32", "v.s.rcp.f32", Valu, &[ScalarTrans], WF32S_RF32SCKNM, &[(&VOP3_SDST_2G, 644)]).reads(&[EXEC]),
    op("v_s_rsq_f16", "v.s.rsq.f16", Valu, &[ScalarTrans], WP32S_RF16SKNM, &[(&VOP3_SDST_2F, 647)]).reads(&[EXEC]),
    op("v_s_rsq_f32", "v.s.rsq.f32", Valu, &[ScalarTrans], WF32S_RF32SCKNM, &[(&VOP3_SDST_2G, 646)]).reads(&[EXEC]),
    op("v_s_sqrt_f16", "v.s.sqrt.f16", Valu, &[ScalarTrans], WP32S_RF16SKNM, &[(&VOP3_SDST_2F, 649)]).reads(&[EXEC]),
    op("v_s_sqrt_f32", "v.s.sqrt.f32", Valu, &[ScalarTrans], WF32S_RF32SCKNM, &[(&VOP3_SDST_2G, 648)]).reads(&[EXEC]),
    op("v_sad_hi_u8", "v.sad.hi.u8", Valu, &[], WI32V_RP32VSCK_RP32VSCK_RI32VSCK, &[(&VOP3_4J, 547)]).reads(&[EXEC]),
    op("v_sad_hi_u8_e64_dpp", "v.sad.hi.u8.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RP32V_RP32VSC_RI32VSC, &[(&VOP3_DPP8_4R, 547), (&VOP3_DPP8_4S, 547), (&VOP3_DPP16_4I, 547)]).of("v_sad_hi_u8").reads(&[EXEC]),
    op("v_sad_u16", "v.sad.u16", Valu, &[], WI32V_RP32VSCK_RP32VSCK_RI32VSCK, &[(&VOP3_4J, 548)]).reads(&[EXEC]),
    op("v_sad_u16_e64_dpp", "v.sad.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RP32V_RP32VSC_RI32VSC, &[(&VOP3_DPP8_4R, 548), (&VOP3_DPP8_4S, 548), (&VOP3_DPP16_4I, 548)]).of("v_sad_u16").reads(&[EXEC]),
    op("v_sad_u32", "v.sad.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4J, 549)]).reads(&[EXEC]),
    op("v_sad_u32_e64_dpp", "v.sad.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4R, 549), (&VOP3_DPP8_4S, 549), (&VOP3_DPP16_4I, 549)]).of("v_sad_u32").reads(&[EXEC]),
    op("v_sad_u8", "v.sad.u8", Valu, &[], WI32V_RP32VSCK_RP32VSCK_RI32VSCK, &[(&VOP3_4J, 546)]).reads(&[EXEC]),
    op("v_sad_u8_e64_dpp", "v.sad.u8.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RP32V_RP32VSC_RI32VSC, &[(&VOP3_DPP8_4R, 546), (&VOP3_DPP8_4S, 546), (&VOP3_DPP16_4I, 546)]).of("v_sad_u8").reads(&[EXEC]),
    op("v_sat_pk_u8_i16", "v.sat.pk.u8.i16", Valu, &[Partial], WP16V_RP32VSCK, &[(&VOP1_2, 98), (&VOP3_2N, 482)]).reads(&[EXEC]),
    op("v_sat_pk_u8_i16_dpp", "v.sat.pk.u8.i16.dpp", Valu, &[CrossLane, Partial, Dpp], WP16V_RP32V, &[(&VOP1_DPP8_2, 98), (&VOP1_DPP8_2A, 98), (&VOP1_DPP16_2, 98)]).of("v_sat_pk_u8_i16").reads(&[EXEC]),
    op("v_sat_pk_u8_i16_e32", "v.sat.pk.u8.i16", Valu, &[Partial], WP16V_RP32VSCK, &[(&VOP1_2, 98)]).of("v_sat_pk_u8_i16").reads(&[EXEC]),
    op("v_sat_pk_u8_i16_e64", "v.sat.pk.u8.i16", Valu, &[Partial], WP16V_RP32VSCK, &[(&VOP3_2N, 482)]).of("v_sat_pk_u8_i16").reads(&[EXEC]),
    op("v_sat_pk_u8_i16_e64_dpp", "v.sat.pk.u8.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WP16V_RP32V, &[(&VOP3_DPP8_2X, 482), (&VOP3_DPP8_2Y, 482), (&VOP3_DPP16_2L, 482)]).of("v_sat_pk_u8_i16").reads(&[EXEC]),
    op("v_sin_f16", "v.sin.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 96), (&VOP3_2A, 480)]).reads(&[EXEC]),
    op("v_sin_f16_dpp", "v.sin.f16.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 96), (&VOP1_DPP8_2A, 96), (&VOP1_DPP16_2A, 96)]).of("v_sin_f16").reads(&[EXEC]),
    op("v_sin_f16_e32", "v.sin.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 96)]).of("v_sin_f16").reads(&[EXEC]),
    op("v_sin_f16_e64", "v.sin.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 480)]).of("v_sin_f16").reads(&[EXEC]),
    op("v_sin_f16_e64_dpp", "v.sin.f16.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 480), (&VOP3_DPP8_2C, 480), (&VOP3_DPP16_2A, 480)]).of("v_sin_f16").reads(&[EXEC]),
    op("v_sin_f32", "v.sin.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 53), (&VOP3_2B, 437)]).reads(&[EXEC]),
    op("v_sin_f32_dpp", "v.sin.f32.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 53), (&VOP1_DPP8_2A, 53), (&VOP1_DPP16_2A, 53)]).of("v_sin_f32").reads(&[EXEC]),
    op("v_sin_f32_e32", "v.sin.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 53)]).of("v_sin_f32").reads(&[EXEC]),
    op("v_sin_f32_e64", "v.sin.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP3_2B, 437)]).of("v_sin_f32").reads(&[EXEC]),
    op("v_sin_f32_e64_dpp", "v.sin.f32.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 437), (&VOP3_DPP8_2E, 437), (&VOP3_DPP16_2B, 437)]).of("v_sin_f32").reads(&[EXEC]),
    op("v_sqrt_f16", "v.sqrt.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 85), (&VOP3_2A, 469)]).reads(&[EXEC]),
    op("v_sqrt_f16_dpp", "v.sqrt.f16.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 85), (&VOP1_DPP8_2A, 85), (&VOP1_DPP16_2A, 85)]).of("v_sqrt_f16").reads(&[EXEC]),
    op("v_sqrt_f16_e32", "v.sqrt.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 85)]).of("v_sqrt_f16").reads(&[EXEC]),
    op("v_sqrt_f16_e64", "v.sqrt.f16", Valu, &[Trans, Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 469)]).of("v_sqrt_f16").reads(&[EXEC]),
    op("v_sqrt_f16_e64_dpp", "v.sqrt.f16.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 469), (&VOP3_DPP8_2C, 469), (&VOP3_DPP16_2A, 469)]).of("v_sqrt_f16").reads(&[EXEC]),
    op("v_sqrt_f32", "v.sqrt.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 51), (&VOP3_2B, 435)]).reads(&[EXEC]),
    op("v_sqrt_f32_dpp", "v.sqrt.f32.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 51), (&VOP1_DPP8_2A, 51), (&VOP1_DPP16_2A, 51)]).of("v_sqrt_f32").reads(&[EXEC]),
    op("v_sqrt_f32_e32", "v.sqrt.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP1_2, 51)]).of("v_sqrt_f32").reads(&[EXEC]),
    op("v_sqrt_f32_e64", "v.sqrt.f32", Valu, &[Trans], WF32V_RF32VSCKNM, &[(&VOP3_2B, 435)]).of("v_sqrt_f32").reads(&[EXEC]),
    op("v_sqrt_f32_e64_dpp", "v.sqrt.f32.e64.dpp", Valu, &[CrossLane, Partial, Trans, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 435), (&VOP3_DPP8_2E, 435), (&VOP3_DPP16_2B, 435)]).of("v_sqrt_f32").reads(&[EXEC]),
    op("v_sqrt_f64", "v.sqrt.f64", Valu, &[NoClause, Trans], WF64V_RF64VSCKNM, &[(&VOP1_2, 52), (&VOP3_2B, 436)]).reads(&[EXEC]),
    op("v_sqrt_f64_e32", "v.sqrt.f64", Valu, &[NoClause, Trans], WF64V_RF64VSCKNM, &[(&VOP1_2, 52)]).of("v_sqrt_f64").reads(&[EXEC]),
    op("v_sqrt_f64_e64", "v.sqrt.f64", Valu, &[NoClause, Trans], WF64V_RF64VSCKNM, &[(&VOP3_2B, 436)]).of("v_sqrt_f64").reads(&[EXEC]),
    op("v_sub_co_ci_u32", "v.subb.co.u32", Valu, &[MaskOfM0], WI32V_WI32S_RI32VSCK_RI32VSCK_RI32S, &[(&VOP2_5, 33), (&VOP3SD_5, 289)]).reads(&[EXEC]),
    op("v_sub_co_ci_u32_dpp", "v.subb.co.u32.dpp", Valu, &[CrossLane, Partial, Dpp, MaskOfM0], WI32V_WI32S_RI32V_RI32V_RI32S, &[(&VOP2_DPP8_5, 33), (&VOP2_DPP8_5A, 33), (&VOP2_DPP16_5, 33)]).of("v_sub_co_ci_u32").reads(&[EXEC]),
    op("v_sub_co_ci_u32_e32", "v.subb.co.u32", Valu, &[MaskOfM0], WI32V_WI32S_RI32VSCK_RI32VSCK_RI32S, &[(&VOP2_5, 33)]).of("v_sub_co_ci_u32").reads(&[EXEC]),
    op("v_sub_co_ci_u32_e64", "v.subb.co.u32", Valu, &[MaskOfM0], WI32V_WI32S_RI32VSCK_RI32VSCK_RI32S, &[(&VOP3SD_5, 289)]).of("v_sub_co_ci_u32").reads(&[EXEC]),
    op("v_sub_co_ci_u32_e64_dpp", "v.subb.co.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp, MaskOfM0], WI32V_WI32S_RI32V_RI32VSC_RI32S, &[(&VOP3SD_DPP8_5, 289), (&VOP3SD_DPP8_5A, 289), (&VOP3SD_DPP16_5, 289)]).of("v_sub_co_ci_u32").reads(&[EXEC]),
    op("v_sub_co_u32", "v.sub.co.u32", Valu, &[], WI32V_WI32S_RI32VSCK_RI32VSCK, &[(&VOP3SD_4, 769)]).reads(&[EXEC]),
    op("v_sub_co_u32_e64_dpp", "v.sub.co.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_WI32S_RI32V_RI32VSC, &[(&VOP3SD_DPP8_4, 769), (&VOP3SD_DPP8_4A, 769), (&VOP3SD_DPP16_4, 769)]).of("v_sub_co_u32").reads(&[EXEC]),
    op("v_sub_f16", "v.sub.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 51), (&VOP3_3, 307)]).reads(&[EXEC]),
    op("v_sub_f16_dpp", "v.sub.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VNM, &[(&VOP2_DPP8_3, 51), (&VOP2_DPP8_3A, 51), (&VOP2_DPP16_3, 51)]).of("v_sub_f16").reads(&[EXEC]),
    op("v_sub_f16_e32", "v.sub.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 51)]).of("v_sub_f16").reads(&[EXEC]),
    op("v_sub_f16_e64", "v.sub.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3, 307)]).of("v_sub_f16").reads(&[EXEC]),
    op("v_sub_f16_e64_dpp", "v.sub.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3L, 307), (&VOP3_DPP8_3M, 307), (&VOP3_DPP16_3F, 307)]).of("v_sub_f16").reads(&[EXEC]),
    op("v_sub_f32", "v.sub.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 4), (&VOP3_3A, 260)]).reads(&[EXEC]),
    op("v_sub_f32_dpp", "v.sub.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VNM, &[(&VOP2_DPP8_3, 4), (&VOP2_DPP8_3A, 4), (&VOP2_DPP16_3, 4)]).of("v_sub_f32").reads(&[EXEC]),
    op("v_sub_f32_e32", "v.sub.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 4)]).of("v_sub_f32").reads(&[EXEC]),
    op("v_sub_f32_e64", "v.sub.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3A, 260)]).of("v_sub_f32").reads(&[EXEC]),
    op("v_sub_f32_e64_dpp", "v.sub.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3N, 260), (&VOP3_DPP8_3O, 260), (&VOP3_DPP16_3G, 260)]).of("v_sub_f32").reads(&[EXEC]),
    op("v_sub_nc_i16", "v.sub.i16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3B, 782)]).reads(&[EXEC]),
    op("v_sub_nc_i16_e64_dpp", "v.sub.i16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 782), (&VOP3_DPP8_3A, 782), (&VOP3_DPP16_3, 782)]).of("v_sub_nc_i16").reads(&[EXEC]),
    op("v_sub_nc_i32", "v.sub.i32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3C, 805)]).calc(Sub, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_sub_nc_i32_e64_dpp", "v.sub.i32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 805), (&VOP3_DPP8_3C, 805), (&VOP3_DPP16_3A, 805)]).of("v_sub_nc_i32").reads(&[EXEC]),
    op("v_sub_nc_u16", "v.sub.u16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3B, 772)]).reads(&[EXEC]),
    op("v_sub_nc_u16_e64_dpp", "v.sub.u16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 772), (&VOP3_DPP8_3A, 772), (&VOP3_DPP16_3, 772)]).of("v_sub_nc_u16").reads(&[EXEC]),
    op("v_sub_nc_u32", "v.sub.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 38), (&VOP3_3C, 294)]).calc(Sub, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_sub_nc_u32_dpp", "v.sub.u32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 38), (&VOP2_DPP8_3A, 38), (&VOP2_DPP16_3A, 38)]).of("v_sub_nc_u32").reads(&[EXEC]),
    op("v_sub_nc_u32_e32", "v.sub.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 38)]).of("v_sub_nc_u32").calc(Sub, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_sub_nc_u32_e64", "v.sub.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3C, 294)]).of("v_sub_nc_u32").calc(Sub, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_sub_nc_u32_e64_dpp", "v.sub.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 294), (&VOP3_DPP8_3C, 294), (&VOP3_DPP16_3A, 294)]).of("v_sub_nc_u32").reads(&[EXEC]),
    op("v_subrev_co_ci_u32", "v.subbrev.co.u32", Valu, &[MaskOfM0], WI32V_WI32S_RI32VSCK_RI32VSCK_RI32S, &[(&VOP2_5, 34), (&VOP3SD_5, 290)]).reads(&[EXEC]),
    op("v_subrev_co_ci_u32_dpp", "v.subbrev.co.u32.dpp", Valu, &[CrossLane, Partial, Dpp, MaskOfM0, SecondMoves], WI32V_WI32S_RI32V_RI32V_RI32S, &[(&VOP2_DPP8_5, 34), (&VOP2_DPP8_5A, 34), (&VOP2_DPP16_5, 34)]).of("v_subrev_co_ci_u32").reads(&[EXEC]),
    op("v_subrev_co_ci_u32_e32", "v.subbrev.co.u32", Valu, &[MaskOfM0], WI32V_WI32S_RI32VSCK_RI32VSCK_RI32S, &[(&VOP2_5, 34)]).of("v_subrev_co_ci_u32").reads(&[EXEC]),
    op("v_subrev_co_ci_u32_e64", "v.subbrev.co.u32", Valu, &[MaskOfM0], WI32V_WI32S_RI32VSCK_RI32VSCK_RI32S, &[(&VOP3SD_5, 290)]).of("v_subrev_co_ci_u32").reads(&[EXEC]),
    op("v_subrev_co_ci_u32_e64_dpp", "v.subbrev.co.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp, MaskOfM0, SecondMoves], WI32V_WI32S_RI32V_RI32VSC_RI32S, &[(&VOP3SD_DPP8_5, 290), (&VOP3SD_DPP8_5A, 290), (&VOP3SD_DPP16_5, 290)]).of("v_subrev_co_ci_u32").reads(&[EXEC]),
    op("v_subrev_co_u32", "v.subrev.co.u32", Valu, &[], WI32V_WI32S_RI32VSCK_RI32VSCK, &[(&VOP3SD_4, 770)]).reads(&[EXEC]),
    op("v_subrev_co_u32_e64_dpp", "v.subrev.co.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp, SecondMoves], WI32V_WI32S_RI32V_RI32V, &[(&VOP3SD_DPP8_4, 770), (&VOP3SD_DPP8_4A, 770), (&VOP3SD_DPP16_4, 770)]).of("v_subrev_co_u32").reads(&[EXEC]),
    op("v_subrev_f16", "v.subrev.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 52), (&VOP3_3, 308)]).reads(&[EXEC]),
    op("v_subrev_f16_dpp", "v.subrev.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VNM, &[(&VOP2_DPP8_3, 52), (&VOP2_DPP8_3A, 52), (&VOP2_DPP16_3, 52)]).of("v_subrev_f16").reads(&[EXEC]),
    op("v_subrev_f16_e32", "v.subrev.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP2_3, 52)]).of("v_subrev_f16").reads(&[EXEC]),
    op("v_subrev_f16_e64", "v.subrev.f16", Valu, &[Partial], WF16V_RF16VSCKNM_RF16VSCKNM, &[(&VOP3_3, 308)]).of("v_subrev_f16").reads(&[EXEC]),
    op("v_subrev_f16_e64_dpp", "v.subrev.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM_RF16VSCNM, &[(&VOP3_DPP8_3L, 308), (&VOP3_DPP8_3M, 308), (&VOP3_DPP16_3F, 308)]).of("v_subrev_f16").reads(&[EXEC]),
    op("v_subrev_f32", "v.subrev.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 5), (&VOP3_3A, 261)]).reads(&[EXEC]),
    op("v_subrev_f32_dpp", "v.subrev.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VNM, &[(&VOP2_DPP8_3, 5), (&VOP2_DPP8_3A, 5), (&VOP2_DPP16_3, 5)]).of("v_subrev_f32").reads(&[EXEC]),
    op("v_subrev_f32_e32", "v.subrev.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP2_3, 5)]).of("v_subrev_f32").reads(&[EXEC]),
    op("v_subrev_f32_e64", "v.subrev.f32", Valu, &[], WF32V_RF32VSCKNM_RF32VSCKNM, &[(&VOP3_3A, 261)]).of("v_subrev_f32").reads(&[EXEC]),
    op("v_subrev_f32_e64_dpp", "v.subrev.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM_RF32VSCNM, &[(&VOP3_DPP8_3N, 261), (&VOP3_DPP8_3O, 261), (&VOP3_DPP16_3G, 261)]).of("v_subrev_f32").reads(&[EXEC]),
    op("v_subrev_nc_u32", "v.subrev.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 39), (&VOP3_3C, 295)]).calc(Sub, [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_subrev_nc_u32_dpp", "v.subrev.u32.dpp", Valu, &[CrossLane, Partial, Dpp, SecondMoves], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 39), (&VOP2_DPP8_3A, 39), (&VOP2_DPP16_3A, 39)]).of("v_subrev_nc_u32").reads(&[EXEC]),
    op("v_subrev_nc_u32_e32", "v.subrev.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 39)]).of("v_subrev_nc_u32").calc(Sub, [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_subrev_nc_u32_e64", "v.subrev.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3C, 295)]).of("v_subrev_nc_u32").calc(Sub, [At(2), At(1), Just(0)]).reads(&[EXEC]),
    op("v_subrev_nc_u32_e64_dpp", "v.subrev.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp, SecondMoves], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 295), (&VOP3_DPP8_3C, 295), (&VOP3_DPP16_3A, 295)]).of("v_subrev_nc_u32").reads(&[EXEC]),
    op("v_swap_b16", "v.swap.b16", Valu, &[Foreign, Partial], RWI16V_RWI16V, &[(&VOP1_2, 102)]).reads(&[EXEC]),
    op("v_swap_b32", "v.swap.b32", Valu, &[], RWI32V_RWI32V, &[(&VOP1_2, 101)]).reads(&[EXEC]),
    op("v_swaprel_b32", "v.swaprel.b32", Valu, &[Foreign], RWI32V_RWI32V, &[(&VOP1_2, 104)]).reads(&[EXEC, M0]),
    op("v_swmmac_bf16_16x16x32_bf16", "v.swmmac.bf16.16x16x32.bf16", Matrix, &[CrossLane], RWI128V_RI128V_RI256V_RI32V, &[(&VOP3P_4D, 83)]).reads(&[EXEC]),
    op("v_swmmac_f16_16x16x32_f16", "v.swmmac.f16.16x16x32.f16", Matrix, &[CrossLane], RWI128V_RI128V_RI256V_RI32V, &[(&VOP3P_4D, 82)]).reads(&[EXEC]),
    op("v_swmmac_f32_16x16x32_bf16", "v.swmmac.f32.16x16x32.bf16", Matrix, &[CrossLane], RWI256V_RI128V_RI256V_RI32V, &[(&VOP3P_4D, 81)]).reads(&[EXEC]),
    op("v_swmmac_f32_16x16x32_bf8_bf8", "v.swmmac.f32.16x16x32.bf8.bf8", Matrix, &[CrossLane], RWI256V_RI64V_RI128V_RI32V, &[(&VOP3P_4E, 90)]).reads(&[EXEC]),
    op("v_swmmac_f32_16x16x32_bf8_fp8", "v.swmmac.f32.16x16x32.bf8.fp8", Matrix, &[CrossLane], RWI256V_RI64V_RI128V_RI32V, &[(&VOP3P_4E, 89)]).reads(&[EXEC]),
    op("v_swmmac_f32_16x16x32_f16", "v.swmmac.f32.16x16x32.f16", Matrix, &[CrossLane], RWI256V_RI128V_RI256V_RI32V, &[(&VOP3P_4D, 80)]).reads(&[EXEC]),
    op("v_swmmac_f32_16x16x32_fp8_bf8", "v.swmmac.f32.16x16x32.fp8.bf8", Matrix, &[CrossLane], RWI256V_RI64V_RI128V_RI32V, &[(&VOP3P_4E, 88)]).reads(&[EXEC]),
    op("v_swmmac_f32_16x16x32_fp8_fp8", "v.swmmac.f32.16x16x32.fp8.fp8", Matrix, &[CrossLane], RWI256V_RI64V_RI128V_RI32V, &[(&VOP3P_4E, 87)]).reads(&[EXEC]),
    op("v_swmmac_i32_16x16x32_iu4", "v.swmmac.i32.16x16x32.iu4", Matrix, &[CrossLane], RWI256V_RI32V_RI64V_RI32V, &[(&VOP3P_4F, 85)]).reads(&[EXEC]),
    op("v_swmmac_i32_16x16x32_iu8", "v.swmmac.i32.16x16x32.iu8", Matrix, &[CrossLane], RWI256V_RI64V_RI128V_RI32V, &[(&VOP3P_4F, 84)]).reads(&[EXEC]),
    op("v_swmmac_i32_16x16x64_iu4", "v.swmmac.i32.16x16x64.iu4", Matrix, &[CrossLane], RWI256V_RI64V_RI128V_RI32V, &[(&VOP3P_4G, 86)]).reads(&[EXEC]),
    op("v_trig_preop_f64", "v.trig.preop.f64", Valu, &[NoClause], WF64V_RF64VSCKNM_RI32VSCK, &[(&VOP3_3J, 815)]).reads(&[EXEC]),
    op("v_trunc_f16", "v.trunc.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 93), (&VOP3_2A, 477)]).reads(&[EXEC]),
    op("v_trunc_f16_dpp", "v.trunc.f16.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP1_DPP8_2, 93), (&VOP1_DPP8_2A, 93), (&VOP1_DPP16_2A, 93)]).of("v_trunc_f16").reads(&[EXEC]),
    op("v_trunc_f16_e32", "v.trunc.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP1_2, 93)]).of("v_trunc_f16").reads(&[EXEC]),
    op("v_trunc_f16_e64", "v.trunc.f16", Valu, &[Partial], WF16V_RF16VSCKNM, &[(&VOP3_2A, 477)]).of("v_trunc_f16").reads(&[EXEC]),
    op("v_trunc_f16_e64_dpp", "v.trunc.f16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF16V_RF16VNM, &[(&VOP3_DPP8_2B, 477), (&VOP3_DPP8_2C, 477), (&VOP3_DPP16_2A, 477)]).of("v_trunc_f16").reads(&[EXEC]),
    op("v_trunc_f32", "v.trunc.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 33), (&VOP3_2B, 417)]).reads(&[EXEC]),
    op("v_trunc_f32_dpp", "v.trunc.f32.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP1_DPP8_2, 33), (&VOP1_DPP8_2A, 33), (&VOP1_DPP16_2A, 33)]).of("v_trunc_f32").reads(&[EXEC]),
    op("v_trunc_f32_e32", "v.trunc.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP1_2, 33)]).of("v_trunc_f32").reads(&[EXEC]),
    op("v_trunc_f32_e64", "v.trunc.f32", Valu, &[], WF32V_RF32VSCKNM, &[(&VOP3_2B, 417)]).of("v_trunc_f32").reads(&[EXEC]),
    op("v_trunc_f32_e64_dpp", "v.trunc.f32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WF32V_RF32VNM, &[(&VOP3_DPP8_2D, 417), (&VOP3_DPP8_2E, 417), (&VOP3_DPP16_2B, 417)]).of("v_trunc_f32").reads(&[EXEC]),
    op("v_trunc_f64", "v.trunc.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 23), (&VOP3_2B, 407)]).reads(&[EXEC]),
    op("v_trunc_f64_e32", "v.trunc.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP1_2, 23)]).of("v_trunc_f64").reads(&[EXEC]),
    op("v_trunc_f64_e64", "v.trunc.f64", Valu, &[NoClause], WF64V_RF64VSCKNM, &[(&VOP3_2B, 407)]).of("v_trunc_f64").reads(&[EXEC]),
    op("v_wmma_bf16_16x16x16_bf16", "v.wmma.bf16.16x16x16.bf16", Matrix, &[CrossLane], WI128V_RI128V_RI128V_RI128VC, &[(&VOP3P_4H, 67)]).reads(&[EXEC]),
    op("v_wmma_f16_16x16x16_f16", "v.wmma.f16.16x16x16.f16", Matrix, &[CrossLane], WI128V_RI128V_RI128V_RI128VC, &[(&VOP3P_4H, 66)]).reads(&[EXEC]),
    op("v_wmma_f32_16x16x16_bf16", "v.wmma.f32.16x16x16.bf16", Matrix, &[CrossLane], WI256V_RI128V_RI128V_RI256VC, &[(&VOP3P_4H, 65)]).reads(&[EXEC]),
    op("v_wmma_f32_16x16x16_bf8_bf8", "v.wmma.f32.16x16x16.bf8.bf8", Matrix, &[CrossLane], WI256V_RI64V_RI64V_RI256VC, &[(&VOP3P_4A, 73)]).reads(&[EXEC]),
    op("v_wmma_f32_16x16x16_bf8_fp8", "v.wmma.f32.16x16x16.bf8.fp8", Matrix, &[CrossLane], WI256V_RI64V_RI64V_RI256VC, &[(&VOP3P_4A, 72)]).reads(&[EXEC]),
    op("v_wmma_f32_16x16x16_f16", "v.wmma.f32.16x16x16.f16", Matrix, &[CrossLane], WI256V_RI128V_RI128V_RI256VC, &[(&VOP3P_4H, 64)]).reads(&[EXEC]),
    op("v_wmma_f32_16x16x16_fp8_bf8", "v.wmma.f32.16x16x16.fp8.bf8", Matrix, &[CrossLane], WI256V_RI64V_RI64V_RI256VC, &[(&VOP3P_4A, 71)]).reads(&[EXEC]),
    op("v_wmma_f32_16x16x16_fp8_fp8", "v.wmma.f32.16x16x16.fp8.fp8", Matrix, &[CrossLane], WI256V_RI64V_RI64V_RI256VC, &[(&VOP3P_4A, 70)]).reads(&[EXEC]),
    op("v_wmma_i32_16x16x16_iu4", "v.wmma.i32.16x16x16.iu4", Matrix, &[CrossLane], WI256V_RI32V_RI32V_RI256VC, &[(&VOP3P_4G, 69)]).reads(&[EXEC]),
    op("v_wmma_i32_16x16x16_iu8", "v.wmma.i32.16x16x16.iu8", Matrix, &[CrossLane], WI256V_RI64V_RI64V_RI256VC, &[(&VOP3P_4G, 68)]).reads(&[EXEC]),
    op("v_wmma_i32_16x16x32_iu4", "v.wmma.i32.16x16x32.iu4", Matrix, &[CrossLane], WI256V_RI64V_RI64V_RI256VC, &[(&VOP3P_4G, 74)]).reads(&[EXEC]),
    op("v_writelane_b32", "v.writelane.b32", Valu, &[Partial, Lane], WI32V_RI32SCK_RI32S0C, &[(&VOP3_3E, 865)]),
    op("v_xad_u32", "v.xad.u32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 581)]).reads(&[EXEC]),
    op("v_xad_u32_e64_dpp", "v.xad.u32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 581), (&VOP3_DPP8_4A, 581), (&VOP3_DPP16_4, 581)]).of("v_xad_u32").reads(&[EXEC]),
    op("v_xnor_b32", "v.xnor.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 30), (&VOP3_3E, 286)]).reads(&[EXEC]),
    op("v_xnor_b32_dpp", "v.xnor.b32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 30), (&VOP2_DPP8_3A, 30), (&VOP2_DPP16_3A, 30)]).of("v_xnor_b32").reads(&[EXEC]),
    op("v_xnor_b32_e32", "v.xnor.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 30)]).of("v_xnor_b32").reads(&[EXEC]),
    op("v_xnor_b32_e64", "v.xnor.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 286)]).of("v_xnor_b32").reads(&[EXEC]),
    op("v_xnor_b32_e64_dpp", "v.xnor.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 286), (&VOP3_DPP8_3C, 286), (&VOP3_DPP16_3A, 286)]).of("v_xnor_b32").reads(&[EXEC]),
    op("v_xor3_b32", "v.xor3.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK_RI32VSCK, &[(&VOP3_4, 576)]).reads(&[EXEC]),
    op("v_xor3_b32_e64_dpp", "v.xor3.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC_RI32VSC, &[(&VOP3_DPP8_4, 576), (&VOP3_DPP8_4A, 576), (&VOP3_DPP16_4, 576)]).of("v_xor3_b32").reads(&[EXEC]),
    op("v_xor_b16", "v.xor.b16", Valu, &[Partial], WI16V_RI16VSCK_RI16VSCK, &[(&VOP3_3D, 868)]).reads(&[EXEC]),
    op("v_xor_b16_e64_dpp", "v.xor.b16.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI16V_RI16V_RI16VSC, &[(&VOP3_DPP8_3, 868), (&VOP3_DPP8_3A, 868), (&VOP3_DPP16_3, 868)]).of("v_xor_b16").reads(&[EXEC]),
    op("v_xor_b32", "v.xor.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 29), (&VOP3_3E, 285)]).calc(Xor, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_xor_b32_dpp", "v.xor.b32.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32V, &[(&VOP2_DPP8_3, 29), (&VOP2_DPP8_3A, 29), (&VOP2_DPP16_3A, 29)]).of("v_xor_b32").reads(&[EXEC]),
    op("v_xor_b32_e32", "v.xor.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP2_3, 29)]).of("v_xor_b32").calc(Xor, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_xor_b32_e64", "v.xor.b32", Valu, &[], WI32V_RI32VSCK_RI32VSCK, &[(&VOP3_3E, 285)]).of("v_xor_b32").calc(Xor, [At(1), At(2), Just(0)]).reads(&[EXEC]),
    op("v_xor_b32_e64_dpp", "v.xor.b32.e64.dpp", Valu, &[CrossLane, Partial, Dpp], WI32V_RI32V_RI32VSC, &[(&VOP3_DPP8_3B, 285), (&VOP3_DPP8_3C, 285), (&VOP3_DPP16_3A, 285)]).of("v_xor_b32").reads(&[EXEC]),
];

pub static DOTTED: &[(&str, &str)] = &[
    ("buffer.atomic.max.f32", "buffer_atomic_max_num_f32"),
    ("buffer.atomic.min.f32", "buffer_atomic_min_num_f32"),
    ("ds.load.d16.hi.i8", "ds_load_i8_d16_hi"),
    ("ds.load.d16.hi.u16", "ds_load_u16_d16_hi"),
    ("ds.load.d16.hi.u8", "ds_load_u8_d16_hi"),
    ("ds.load.d16.i8", "ds_load_i8_d16"),
    ("ds.load.d16.u16", "ds_load_u16_d16"),
    ("ds.load.d16.u8", "ds_load_u8_d16"),
    ("ds.max.f32", "ds_max_num_f32"),
    ("ds.max.f64", "ds_max_num_f64"),
    ("ds.max.rtn.f32", "ds_max_num_rtn_f32"),
    ("ds.max.rtn.f64", "ds_max_num_rtn_f64"),
    ("ds.min.f32", "ds_min_num_f32"),
    ("ds.min.f64", "ds_min_num_f64"),
    ("ds.min.rtn.f32", "ds_min_num_rtn_f32"),
    ("ds.min.rtn.f64", "ds_min_num_rtn_f64"),
    ("ds.store.d16.hi.b16", "ds_store_b16_d16_hi"),
    ("ds.store.d16.hi.b8", "ds_store_b8_d16_hi"),
    ("flat.atomic.max.f32", "flat_atomic_max_num_f32"),
    ("flat.atomic.min.f32", "flat_atomic_min_num_f32"),
    ("global.atomic.max.f32", "global_atomic_max_num_f32"),
    ("global.atomic.min.f32", "global_atomic_min_num_f32"),
    ("s.add.u32", "s_add_co_u32"),
    ("s.addc.u32", "s_add_co_ci_u32"),
    ("s.andn2.b32", "s_and_not1_b32"),
    ("s.andn2.b64", "s_and_not1_b64"),
    ("s.andn2.saveexec.b32", "s_and_not1_saveexec_b32"),
    ("s.andn2.saveexec.b64", "s_and_not1_saveexec_b64"),
    ("s.andn2.wrexec.b32", "s_and_not1_wrexec_b32"),
    ("s.andn2.wrexec.b64", "s_and_not1_wrexec_b64"),
    ("s.ff1.i32.b32", "s_ctz_i32_b32"),
    ("s.ff1.i32.b64", "s_ctz_i32_b64"),
    ("s.max.f16", "s_max_num_f16"),
    ("s.max.f32", "s_max_num_f32"),
    ("s.min.f16", "s_min_num_f16"),
    ("s.min.f32", "s_min_num_f32"),
    ("s.orn2.b32", "s_or_not1_b32"),
    ("s.orn2.b64", "s_or_not1_b64"),
    ("s.orn2.saveexec.b32", "s_or_not1_saveexec_b32"),
    ("s.orn2.saveexec.b64", "s_or_not1_saveexec_b64"),
    ("s.sub.u32", "s_sub_co_u32"),
    ("s.subb.u32", "s_sub_co_ci_u32"),
    ("v.add.i16", "v_add_nc_i16"),
    ("v.add.i16.e64.dpp", "v_add_nc_i16_e64_dpp"),
    ("v.add.i32", "v_add_nc_i32"),
    ("v.add.i32.e64.dpp", "v_add_nc_i32_e64_dpp"),
    ("v.add.u16", "v_add_nc_u16"),
    ("v.add.u16.e64.dpp", "v_add_nc_u16_e64_dpp"),
    ("v.add.u32", "v_add_nc_u32"),
    ("v.add.u32.dpp", "v_add_nc_u32_dpp"),
    ("v.add.u32.e32", "v_add_nc_u32_e32"),
    ("v.add.u32.e64", "v_add_nc_u32_e64"),
    ("v.add.u32.e64.dpp", "v_add_nc_u32_e64_dpp"),
    ("v.addc.co.u32", "v_add_co_ci_u32"),
    ("v.addc.co.u32.dpp", "v_add_co_ci_u32_dpp"),
    ("v.addc.co.u32.e32", "v_add_co_ci_u32_e32"),
    ("v.addc.co.u32.e64", "v_add_co_ci_u32_e64"),
    ("v.addc.co.u32.e64.dpp", "v_add_co_ci_u32_e64_dpp"),
    ("v.cvt.f32.u80", "v_cvt_f32_ubyte0"),
    ("v.cvt.f32.u80.dpp", "v_cvt_f32_ubyte0_dpp"),
    ("v.cvt.f32.u80.e32", "v_cvt_f32_ubyte0_e32"),
    ("v.cvt.f32.u80.e64", "v_cvt_f32_ubyte0_e64"),
    ("v.cvt.f32.u80.e64.dpp", "v_cvt_f32_ubyte0_e64_dpp"),
    ("v.cvt.f32.u81", "v_cvt_f32_ubyte1"),
    ("v.cvt.f32.u81.dpp", "v_cvt_f32_ubyte1_dpp"),
    ("v.cvt.f32.u81.e32", "v_cvt_f32_ubyte1_e32"),
    ("v.cvt.f32.u81.e64", "v_cvt_f32_ubyte1_e64"),
    ("v.cvt.f32.u81.e64.dpp", "v_cvt_f32_ubyte1_e64_dpp"),
    ("v.cvt.f32.u82", "v_cvt_f32_ubyte2"),
    ("v.cvt.f32.u82.dpp", "v_cvt_f32_ubyte2_dpp"),
    ("v.cvt.f32.u82.e32", "v_cvt_f32_ubyte2_e32"),
    ("v.cvt.f32.u82.e64", "v_cvt_f32_ubyte2_e64"),
    ("v.cvt.f32.u82.e64.dpp", "v_cvt_f32_ubyte2_e64_dpp"),
    ("v.cvt.f32.u83", "v_cvt_f32_ubyte3"),
    ("v.cvt.f32.u83.dpp", "v_cvt_f32_ubyte3_dpp"),
    ("v.cvt.f32.u83.e32", "v_cvt_f32_ubyte3_e32"),
    ("v.cvt.f32.u83.e64", "v_cvt_f32_ubyte3_e64"),
    ("v.cvt.f32.u83.e64.dpp", "v_cvt_f32_ubyte3_e64_dpp"),
    ("v.dual.max.f32", "v_dual_max_num_f32"),
    ("v.dual.max.f32.e32", "v_dual_max_num_f32_e32"),
    ("v.dual.max.f32.e64", "v_dual_max_num_f32_e64"),
    ("v.dual.min.f32", "v_dual_min_num_f32"),
    ("v.dual.min.f32.e32", "v_dual_min_num_f32_e32"),
    ("v.dual.min.f32.e64", "v_dual_min_num_f32_e64"),
    ("v.max.f16", "v_max_num_f16"),
    ("v.max.f16.dpp", "v_max_num_f16_dpp"),
    ("v.max.f16.e32", "v_max_num_f16_e32"),
    ("v.max.f16.e64", "v_max_num_f16_e64"),
    ("v.max.f16.e64.dpp", "v_max_num_f16_e64_dpp"),
    ("v.max.f32", "v_max_num_f32"),
    ("v.max.f32.dpp", "v_max_num_f32_dpp"),
    ("v.max.f32.e32", "v_max_num_f32_e32"),
    ("v.max.f32.e64", "v_max_num_f32_e64"),
    ("v.max.f32.e64.dpp", "v_max_num_f32_e64_dpp"),
    ("v.max.f64", "v_max_num_f64"),
    ("v.max.f64.e32", "v_max_num_f64_e32"),
    ("v.max.f64.e64", "v_max_num_f64_e64"),
    ("v.max3.f16", "v_max3_num_f16"),
    ("v.max3.f16.e64.dpp", "v_max3_num_f16_e64_dpp"),
    ("v.max3.f32", "v_max3_num_f32"),
    ("v.max3.f32.e64.dpp", "v_max3_num_f32_e64_dpp"),
    ("v.maxmin.f16", "v_maxmin_num_f16"),
    ("v.maxmin.f16.e64.dpp", "v_maxmin_num_f16_e64_dpp"),
    ("v.maxmin.f32", "v_maxmin_num_f32"),
    ("v.maxmin.f32.e64.dpp", "v_maxmin_num_f32_e64_dpp"),
    ("v.med3.f16", "v_med3_num_f16"),
    ("v.med3.f16.e64.dpp", "v_med3_num_f16_e64_dpp"),
    ("v.med3.f32", "v_med3_num_f32"),
    ("v.med3.f32.e64.dpp", "v_med3_num_f32_e64_dpp"),
    ("v.min.f16", "v_min_num_f16"),
    ("v.min.f16.dpp", "v_min_num_f16_dpp"),
    ("v.min.f16.e32", "v_min_num_f16_e32"),
    ("v.min.f16.e64", "v_min_num_f16_e64"),
    ("v.min.f16.e64.dpp", "v_min_num_f16_e64_dpp"),
    ("v.min.f32", "v_min_num_f32"),
    ("v.min.f32.dpp", "v_min_num_f32_dpp"),
    ("v.min.f32.e32", "v_min_num_f32_e32"),
    ("v.min.f32.e64", "v_min_num_f32_e64"),
    ("v.min.f32.e64.dpp", "v_min_num_f32_e64_dpp"),
    ("v.min.f64", "v_min_num_f64"),
    ("v.min.f64.e32", "v_min_num_f64_e32"),
    ("v.min.f64.e64", "v_min_num_f64_e64"),
    ("v.min3.f16", "v_min3_num_f16"),
    ("v.min3.f16.e64.dpp", "v_min3_num_f16_e64_dpp"),
    ("v.min3.f32", "v_min3_num_f32"),
    ("v.min3.f32.e64.dpp", "v_min3_num_f32_e64_dpp"),
    ("v.minmax.f16", "v_minmax_num_f16"),
    ("v.minmax.f16.e64.dpp", "v_minmax_num_f16_e64_dpp"),
    ("v.minmax.f32", "v_minmax_num_f32"),
    ("v.minmax.f32.e64.dpp", "v_minmax_num_f32_e64_dpp"),
    ("v.pk.max.f16", "v_pk_max_num_f16"),
    ("v.pk.min.f16", "v_pk_min_num_f16"),
    ("v.sub.i16", "v_sub_nc_i16"),
    ("v.sub.i16.e64.dpp", "v_sub_nc_i16_e64_dpp"),
    ("v.sub.i32", "v_sub_nc_i32"),
    ("v.sub.i32.e64.dpp", "v_sub_nc_i32_e64_dpp"),
    ("v.sub.u16", "v_sub_nc_u16"),
    ("v.sub.u16.e64.dpp", "v_sub_nc_u16_e64_dpp"),
    ("v.sub.u32", "v_sub_nc_u32"),
    ("v.sub.u32.dpp", "v_sub_nc_u32_dpp"),
    ("v.sub.u32.e32", "v_sub_nc_u32_e32"),
    ("v.sub.u32.e64", "v_sub_nc_u32_e64"),
    ("v.sub.u32.e64.dpp", "v_sub_nc_u32_e64_dpp"),
    ("v.subb.co.u32", "v_sub_co_ci_u32"),
    ("v.subb.co.u32.dpp", "v_sub_co_ci_u32_dpp"),
    ("v.subb.co.u32.e32", "v_sub_co_ci_u32_e32"),
    ("v.subb.co.u32.e64", "v_sub_co_ci_u32_e64"),
    ("v.subb.co.u32.e64.dpp", "v_sub_co_ci_u32_e64_dpp"),
    ("v.subbrev.co.u32", "v_subrev_co_ci_u32"),
    ("v.subbrev.co.u32.dpp", "v_subrev_co_ci_u32_dpp"),
    ("v.subbrev.co.u32.e32", "v_subrev_co_ci_u32_e32"),
    ("v.subbrev.co.u32.e64", "v_subrev_co_ci_u32_e64"),
    ("v.subbrev.co.u32.e64.dpp", "v_subrev_co_ci_u32_e64_dpp"),
    ("v.subrev.u32", "v_subrev_nc_u32"),
    ("v.subrev.u32.dpp", "v_subrev_nc_u32_dpp"),
    ("v.subrev.u32.e32", "v_subrev_nc_u32_e32"),
    ("v.subrev.u32.e64", "v_subrev_nc_u32_e64"),
    ("v.subrev.u32.e64.dpp", "v_subrev_nc_u32_e64_dpp"),
];
