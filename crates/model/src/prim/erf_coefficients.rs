// @generated Chebyshev interpolant and double-double erf/erfcx constants
// (computed via Python's decimal module). Do not edit by hand.
//! The constants of stage one of [`super::erf`] and [`super::gelu`]: Chebyshev
//! interpolants of erf and erfcx = e^(z^2) erfc, each converted to a polynomial
//! in a shifted variable and every coefficient rounded once to binary64, and
//! the double-double constants of stage two.

use crate::dd::Dd;

/// `P(w)` with erf(z) = z P(z^2) for z <= 1/2 (w = z^2 in [0, 1/4]), degree 10,
/// lowest coefficient first; with these binary64 coefficients, exactly, within 2^-55.6 of P.
pub(super) const ERF_SMALL: [f64; 11] = [
    f64::from_bits(0x3ff2_0dd7_5042_9b6d), // 1.1283791670955126
    f64::from_bits(0xbfd8_1274_6b03_79e7), // -0.37612638903183754
    f64::from_bits(0x3fbc_e2f2_1a04_2be0), // 0.11283791670955123
    f64::from_bits(0xbf9b_82ce_3128_89f2), // -0.026866170645130034
    f64::from_bits(0x3f75_65bc_d0e5_f5a0), // 0.005223977625403192
    f64::from_bits(0xbf4c_02db_3f9d_6c71), // -0.0008548327016159163
    f64::from_bits(0x3f1f_9a32_4a32_7ab3), // 0.00012055332131175981
    f64::from_bits(0xbeef_4d1c_ff2c_ac2f), // -1.4925586560096415e-05
    f64::from_bits(0x3ebb_9d19_f664_b4c1), // 1.6459034327218912e-06
    f64::from_bits(0xbe85_d768_6c51_0032), // -1.6273138761686977e-07
    f64::from_bits(0x3e4c_60ae_6747_e9bc), // 1.3214378238338438e-08
];

/// erfcx(z) = e^(z^2) erfc(z) for z in [0.5, 1.5] as a polynomial in s = z - 1, degree 17,
/// lowest coefficient first; with these binary64 coefficients, exactly, within 2^-56.0 of erfcx.
pub(super) const ERFCX_A: [f64; 18] = [
    f64::from_bits(0x3fdb_5d87_80f9_56b2), // 0.427583576155807
    f64::from_bits(0xbfd1_7c4e_3f17_c050), // -0.27321201478389856
    f64::from_bits(0x3fc3_c272_83c3_2cbd), // 0.15437156137190824
    f64::from_bits(0xbfb4_4837_f890_6fcc), // -0.07922696894132669
    f64::from_bits(0x3fa3_3cad_0ef5_f604), // 0.03757229621531269
    f64::from_bits(0xbf91_0fcf_1b55_9836), // -0.0166618690904203
    f64::from_bits(0x3f7c_8cb9_58b8_93d1), // 0.0069701423740626415
    f64::from_bits(0xbf66_af26_54da_d28e), // -0.002769064775600966
    f64::from_bits(0x3f51_3526_3365_ae98), // 0.0010502694181821256
    f64::from_bits(0xbf39_0822_3a54_dd6c), // -0.00038195453301478085
    f64::from_bits(0x3f21_84fa_62a3_0f35), // 0.0001336627622717746
    f64::from_bits(0xbf07_ab1b_42ac_1c6c), // -4.5143861219947744e-05
    f64::from_bits(0x3eee_f152_0bda_d316), // 1.4754609192515983e-05
    f64::from_bits(0xbed3_9cb2_6d31_3b35), // -4.675888436513413e-06
    f64::from_bits(0x3eb8_0f28_d120_4b75), // 1.4340410570175926e-06
    f64::from_bits(0xbe9c_d9df_537d_6bd2), // -4.299143543295316e-07
    f64::from_bits(0x3e82_805d_34f1_3fa4), // 1.3784633743013745e-07
    f64::from_bits(0xbe65_0435_7b3d_162c), // -3.914617199714194e-08
];

/// erfcx(z) = e^(z^2) erfc(z) for z in [1.5, 2.5] as a polynomial in s = z - 2, degree 16,
/// lowest coefficient first; with these binary64 coefficients, exactly, within 2^-55.0 of erfcx.
pub(super) const ERFCX_B: [f64; 17] = [
    f64::from_bits(0x3fd0_5867_1b52_c776), // 0.25539567631050575
    f64::from_bits(0xbfbb_5703_4efd_3f72), // -0.1067964618534896
    f64::from_bits(0x3fa5_672b_9ea1_3de6), // 0.04180275260352655
    f64::from_bits(0xbf8f_a9d3_ac95_5e3a), // -0.015460637764291286
    f64::from_bits(0x3f76_4907_215a_3cb7), // 0.005440738537472337
    f64::from_bits(0xbf5e_028e_8a55_b3fc), // -0.0018316642757227877
    f64::from_bits(0x3f43_69ff_a07c_5993), // 0.0005924699953279592
    f64::from_bits(0xbf28_3822_1763_c0f6), // -0.00018477836756104039
    f64::from_bits(0x3f0d_37ba_55be_347b), // 5.572831534470746e-05
    f64::from_bits(0xbef1_15cf_7fad_a5c9), // -1.629371397929793e-05
    f64::from_bits(0x3ed3_6976_cf00_a602), // 4.628174096446473e-06
    f64::from_bits(0xbeb5_77ac_9843_765d), // -1.279561360915426e-06
    f64::from_bits(0x3e97_24bb_6eb7_817c), // 3.448648004649786e-07
    f64::from_bits(0xbe78_4fe5_51e6_6b73), // -9.05696037945163e-08
    f64::from_bits(0x3e59_045a_960b_c5c8), // 2.3298903586765155e-08
    f64::from_bits(0xbe3a_e336_44dd_8790), // -6.260244834540432e-09
    f64::from_bits(0x3e1a_7523_b038_4a8e), // 1.5400336014072522e-09
];

/// erfcx(z) = e^(z^2) erfc(z) for z in [2.5, 4] as a polynomial in s = z - 3.25, degree 16,
/// lowest coefficient first; with these binary64 coefficients, exactly, within 2^-55.9 of erfcx.
pub(super) const ERFCX_C: [f64; 17] = [
    f64::from_bits(0x3fc5_4a7a_08d4_bb45), // 0.16633534842682188
    f64::from_bits(0xbfa8_2a85_22b8_68a0), // -0.04719940232117037
    f64::from_bits(0x3f8a_7edd_c9ee_6425), // 0.012937290883018157
    f64::from_bits(0xbf6c_24b4_9c47_a8b6), // -0.003435471300908234
    f64::from_bits(0x3f4d_0858_57a1_83dc), // 0.0008860045775344011
    f64::from_bits(0xbf2d_25eb_ba13_0b4f), // -0.00022238256955206057
    f64::from_bits(0x3f0c_882f_0230_d5fb), // 5.442040880902426e-05
    f64::from_bits(0xbeeb_45d0_2c6b_57f1), // -1.3004640448437801e-05
    f64::from_bits(0x3ec9_7dd7_9280_2565), // 3.0388320233539232e-06
    f64::from_bits(0xbea7_53c8_5486_4fa6), // -6.952069862447502e-07
    f64::from_bits(0x3e84_ec07_4280_27db), // 1.558809412663323e-07
    f64::from_bits(0xbe62_6943_17fe_b089), // -3.429349515414528e-08
    f64::from_bits(0x3e3f_d052_abab_e092), // 7.4072185561795875e-09
    f64::from_bits(0xbe1a_e401_108f_3aac), // -1.5652413273818979e-09
    f64::from_bits(0x3df6_756d_bdfd_5451), // 3.2681718268240385e-10
    f64::from_bits(0xbdd4_6a24_1f34_2f6d), // -7.42679319093461e-11
    f64::from_bits(0x3db0_788c_659e_7f91), // 1.49801892689003e-11
];

/// The centre of `ERFCX_D`'s variable, (1/121 + 1/16) / 2 rounded: 0.03538223140495868.
pub(super) const V_CENTER: f64 = f64::from_bits(0x3fa2_1d9e_ad7c_d392);

/// z erfcx(z) for z in [4, 11] as a polynomial in w = 1/z^2 - `V_CENTER`, degree 12,
/// lowest coefficient first; with these binary64 coefficients, exactly, within 2^-53.0 of z erfcx(z).
pub(super) const ERFCX_D: [f64; 13] = [
    f64::from_bits(0x3fe1_c012_8a79_a51d), // 0.5546963409989619
    f64::from_bits(0xbfd0_5b56_2327_8d83), // -0.255574735956735
    f64::from_bits(0x3fd5_4ea0_5c25_5eb1), // 0.332923974977784
    f64::from_bits(0xbfe5_e5ce_9f70_3a8e), // -0.68430262699424
    f64::from_bits(0x3ffd_f19f_56b0_40e2), // 1.8714898477810995
    f64::from_bits(0xc019_19bd_2cf1_7e37), // -6.27513570999104
    f64::from_bits(0x4038_97de_f6bd_eb83), // 24.593245908133678
    f64::from_bits(0xc05b_4ddb_b485_5a7b), // -109.21653473875806
    f64::from_bits(0x4080_ce04_93f1_11fc), // 537.7522353013624
    f64::from_bits(0xc0a6_7b0b_cc16_278f), // -2877.5230414317407
    f64::from_bits(0x40d0_4268_00f3_eebf), // 16649.625058158064
    f64::from_bits(0xc0fc_3cb5_105c_a9fd), // -115659.3164946213
    f64::from_bits(0x4127_67db_fe0e_c239), // 766957.9962063498
];

/// 1/n! for n = 0..13, each rounded to the nearest binary64.
pub(super) const EXP_TAYLOR: [f64; 14] = [
    f64::from_bits(0x3ff0_0000_0000_0000), // 1.0
    f64::from_bits(0x3ff0_0000_0000_0000), // 1.0
    f64::from_bits(0x3fe0_0000_0000_0000), // 0.5
    f64::from_bits(0x3fc5_5555_5555_5555), // 0.16666666666666666
    f64::from_bits(0x3fa5_5555_5555_5555), // 0.041666666666666664
    f64::from_bits(0x3f81_1111_1111_1111), // 0.008333333333333333
    f64::from_bits(0x3f56_c16c_16c1_6c17), // 0.001388888888888889
    f64::from_bits(0x3f2a_01a0_1a01_a01a), // 0.0001984126984126984
    f64::from_bits(0x3efa_01a0_1a01_a01a), // 2.48015873015873e-05
    f64::from_bits(0x3ec7_1de3_a556_c734), // 2.7557319223985893e-06
    f64::from_bits(0x3e92_7e4f_b778_9f5c), // 2.755731922398589e-07
    f64::from_bits(0x3e5a_e645_67f5_44e4), // 2.505210838544172e-08
    f64::from_bits(0x3e21_eed8_eff8_d898), // 2.08767569878681e-09
    f64::from_bits(0x3de6_1246_13a8_6d09), // 1.6059043836821613e-10
];

/// 1 / sqrt 2 as a double-double, 0.7071067811865475244008443621048490392848...
pub(super) const FRAC_1_SQRT_2_DD: Dd = Dd {
    hi: f64::from_bits(0x3fe6_a09e_667f_3bcd),
    lo: f64::from_bits(0xbc8b_dd34_13b2_6456),
};

/// 2 / sqrt pi as a double-double, 1.1283791670955125738961589031215451716881...
pub(super) const TWO_OVER_SQRT_PI_DD: Dd = Dd {
    hi: f64::from_bits(0x3ff2_0dd7_5042_9b6d),
    lo: f64::from_bits(0x3c71_ae3a_914f_ed80),
};

/// 1 / sqrt pi as a double-double, 0.5641895835477562869480794515607725858440...
pub(super) const INV_SQRT_PI_DD: Dd = Dd {
    hi: f64::from_bits(0x3fe2_0dd7_5042_9b6d),
    lo: f64::from_bits(0x3c61_ae3a_914f_ed80),
};

/// 1 / sqrt(2 pi), rounded, 0.3989422804014326779399460599343818684758...
pub(super) const INV_SQRT_2PI: f64 = f64::from_bits(0x3fd9_8845_33d4_3651);
