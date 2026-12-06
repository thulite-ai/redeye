//! The table of stage one of [`super::exp`]: 2^(j/64)
//! for j = 0..63, each rounded once to the nearest binary64. Computed at 80
//! decimal digits and verified entry by entry by this file's own double-double
//! test.

/// 2^(j/64), j = 0..63, each the nearest binary64 (so within 2^-53 of it,
/// relatively), with its first 20 decimals.
pub const EXP2_SIXTYFOURTHS: [f64; 64] = [
    f64::from_bits(0x3ff0_0000_0000_0000), // 2^(0/64) = 1.00000000000000000000
    f64::from_bits(0x3ff0_2c9a_3e77_8061), // 2^(1/64) = 1.01088928605170046002
    f64::from_bits(0x3ff0_59b0_d315_8574), // 2^(2/64) = 1.02189714865411667823
    f64::from_bits(0x3ff0_8745_1875_9bc8), // 2^(3/64) = 1.03302487902122842250
    f64::from_bits(0x3ff0_b558_6cf9_890f), // 2^(4/64) = 1.04427378242741384032
    f64::from_bits(0x3ff0_e3ec_32d3_d1a2), // 2^(5/64) = 1.05564517836055715881
    f64::from_bits(0x3ff1_1301_d012_5b51), // 2^(6/64) = 1.06714040067682361817
    f64::from_bits(0x3ff1_429a_aea9_2de0), // 2^(7/64) = 1.07876079775711979374
    f64::from_bits(0x3ff1_72b8_3c7d_517b), // 2^(8/64) = 1.09050773266525765921
    f64::from_bits(0x3ff1_a35b_eb6f_cb75), // 2^(9/64) = 1.10238258330784094356
    f64::from_bits(0x3ff1_d487_3168_b9aa), // 2^(10/64) = 1.11438674259589253631
    f64::from_bits(0x3ff2_063b_8862_8cd6), // 2^(11/64) = 1.12652161860824189979
    f64::from_bits(0x3ff2_387a_6e75_6238), // 2^(12/64) = 1.13878863475669165370
    f64::from_bits(0x3ff2_6b45_65e2_7cdd), // 2^(13/64) = 1.15118922995298270582
    f64::from_bits(0x3ff2_9e9d_f51f_dee1), // 2^(14/64) = 1.16372485877757751381
    f64::from_bits(0x3ff2_d285_a6e4_030b), // 2^(15/64) = 1.17639699165028127628
    f64::from_bits(0x3ff3_06fe_0a31_b715), // 2^(16/64) = 1.18920711500272106672
    f64::from_bits(0x3ff3_3c08_b264_16ff), // 2^(17/64) = 1.20215673145270314210
    f64::from_bits(0x3ff3_71a7_373a_a9cb), // 2^(18/64) = 1.21524735998046887812
    f64::from_bits(0x3ff3_a7db_34e5_9ff7), // 2^(19/64) = 1.22848053610687000569
    f64::from_bits(0x3ff3_dea6_4c12_3422), // 2^(20/64) = 1.24185781207348404859
    f64::from_bits(0x3ff4_160a_21f7_2e2a), // 2^(21/64) = 1.25538075702469108958
    f64::from_bits(0x3ff4_4e08_6061_892d), // 2^(22/64) = 1.26905095719173322255
    f64::from_bits(0x3ff4_86a2_b5c1_3cd0), // 2^(23/64) = 1.28287001607877828073
    f64::from_bits(0x3ff4_bfda_d536_2a27), // 2^(24/64) = 1.29683955465100966593
    f64::from_bits(0x3ff4_f9b2_769d_2ca7), // 2^(25/64) = 1.31096121152476434192
    f64::from_bits(0x3ff5_342b_569d_4f82), // 2^(26/64) = 1.32523664315974129463
    f64::from_bits(0x3ff5_6f47_36b5_27da), // 2^(27/64) = 1.33966752405330300536
    f64::from_bits(0x3ff5_ab07_dd48_5429), // 2^(28/64) = 1.35425554693689272830
    f64::from_bits(0x3ff5_e76f_15ad_2148), // 2^(29/64) = 1.36900242297459061193
    f64::from_bits(0x3ff6_247e_b03a_5585), // 2^(30/64) = 1.38390988196383195487
    f64::from_bits(0x3ff6_6238_8255_2225), // 2^(31/64) = 1.39897967253831114021
    f64::from_bits(0x3ff6_a09e_667f_3bcd), // 2^(32/64) = 1.41421356237309504880
    f64::from_bits(0x3ff6_dfb2_3c65_1a2f), // 2^(33/64) = 1.42961333839197001124
    f64::from_bits(0x3ff7_1f75_e8ec_5f74), // 2^(34/64) = 1.44518080697704662004
    f64::from_bits(0x3ff7_5feb_5642_67c9), // 2^(35/64) = 1.46091779418064698865
    f64::from_bits(0x3ff7_a114_73eb_0187), // 2^(36/64) = 1.47682614593949931139
    f64::from_bits(0x3ff7_e2f3_36cf_4e62), // 2^(37/64) = 1.49290772829126484920
    f64::from_bits(0x3ff8_2589_994c_ce13), // 2^(38/64) = 1.50916442759342273977
    f64::from_bits(0x3ff8_68d9_9b44_92ed), // 2^(39/64) = 1.52559815074453830685
    f64::from_bits(0x3ff8_ace5_422a_a0db), // 2^(40/64) = 1.54221082540794082361
    f64::from_bits(0x3ff8_f1ae_9915_7736), // 2^(41/64) = 1.55900440023783696703
    f64::from_bits(0x3ff9_3737_b0cd_c5e5), // 2^(42/64) = 1.57598084510788648646
    f64::from_bits(0x3ff9_7d82_9fde_4e50), // 2^(43/64) = 1.59314215134226689794
    f64::from_bits(0x3ff9_c491_82a3_f090), // 2^(44/64) = 1.61049033194925430818
    f64::from_bits(0x3ffa_0c66_7b5d_e565), // 2^(45/64) = 1.62802742185734776685
    f64::from_bits(0x3ffa_5503_b23e_255d), // 2^(46/64) = 1.64575547815396484452
    f64::from_bits(0x3ffa_9e6b_5579_fdbf), // 2^(47/64) = 1.66367658032673643505
    f64::from_bits(0x3ffa_e89f_995a_d3ad), // 2^(48/64) = 1.68179283050742908606
    f64::from_bits(0x3ffb_33a2_b84f_15fb), // 2^(49/64) = 1.70010635371852346950
    f64::from_bits(0x3ffb_7f76_f2fb_5e47), // 2^(50/64) = 1.71861929812247791563
    f64::from_bits(0x3ffb_cc1e_904b_c1d2), // 2^(51/64) = 1.73733383527370624899
    f64::from_bits(0x3ffc_199b_dd85_529c), // 2^(52/64) = 1.75625216037329948311
    f64::from_bits(0x3ffc_67f1_2e57_d14b), // 2^(53/64) = 1.77537649252652125255
    f64::from_bits(0x3ffc_b720_dcef_9069), // 2^(54/64) = 1.79470907500310718643
    f64::from_bits(0x3ffd_072d_4a07_897c), // 2^(55/64) = 1.81425217550039875625
    f64::from_bits(0x3ffd_5818_dcfb_a487), // 2^(56/64) = 1.83400808640934246349
    f64::from_bits(0x3ffd_a9e6_03db_3285), // 2^(57/64) = 1.85397912508338556839
    f64::from_bits(0x3ffd_fc97_337b_9b5f), // 2^(58/64) = 1.87416763411029990133
    f64::from_bits(0x3ffe_502e_e78b_3ff6), // 2^(59/64) = 1.89457598158696564134
    f64::from_bits(0x3ffe_a4af_a2a4_90da), // 2^(60/64) = 1.91520656139714729387
    f64::from_bits(0x3ffe_fa1b_ee61_5a27), // 2^(61/64) = 1.93606179349229445060
    f64::from_bits(0x3fff_5076_5b6e_4540), // 2^(62/64) = 1.95714412417540026902
    f64::from_bits(0x3fff_a7c1_819e_90d8), // 2^(63/64) = 1.97845602638795096826
];

/// 2^(j/64) for `j = k mod 64`, the least nonnegative residue, which
/// `k & 63` is in two's complement for every `k`.
pub(super) fn two_to_the_sixtyfourths(k: i32) -> f64 {
    let j = (k & 63).unsigned_abs() as usize;
    // j < 64 always; a NaN would make stage one defer, never decide.
    EXP2_SIXTYFOURTHS.get(j).copied().unwrap_or(f64::NAN)
}

#[cfg(test)]
mod tests {
    use super::{EXP2_SIXTYFOURTHS, two_to_the_sixtyfourths};
    use crate::dd::Dd;

    /// `v^64` in double-double, by six squarings.
    fn sixty_fourth_power(v: Dd) -> Dd {
        (0..6).fold(v, |p, _| p.mul(p))
    }

    /// Each entry `T` is within half an ulp (2^-53, every entry being in
    /// [1, 2)) of 2^(j/64), so it is the nearest binary64: x^64 rises, and
    /// `(T - 2^-53)^64 < 2^j < (T + 2^-53)^64` in double-double, whose six
    /// squarings err by under 2^-96 relatively, far inside either side's
    /// distance.
    #[test]
    fn each_entry_is_the_nearest_binary64() {
        let half_ulp = f64::from_bits(0x3ca0_0000_0000_0000);
        for (j, t) in (0_u64..).zip(EXP2_SIXTYFOURTHS) {
            assert!((1.0..2.0).contains(&t), "2^({j}/64)");
            let power = Dd::of(f64::from_bits((1023 + j) << 52));
            let below = sixty_fourth_power(Dd {
                hi: t,
                lo: -half_ulp,
            })
            .sub(power);
            let above = sixty_fourth_power(Dd {
                hi: t,
                lo: half_ulp,
            })
            .sub(power);
            assert!(below.hi < 0.0, "2^({j}/64): {:e}", below.hi);
            assert!(above.hi > 0.0, "2^({j}/64): {:e}", above.hi);
        }
    }

    /// The residue is the least nonnegative one for negative `k` too, up to
    /// exp's widest reduction, |k| = 13,850.
    #[test]
    fn the_index_is_k_mod_64() {
        for k in -13_850_i32..=13_850 {
            let j = usize::try_from(k.rem_euclid(64)).unwrap_or(usize::MAX);
            assert_eq!(
                two_to_the_sixtyfourths(k).to_bits(),
                EXP2_SIXTYFOURTHS.get(j).copied().unwrap_or(0.0).to_bits(),
                "{k}"
            );
        }
        assert_eq!(two_to_the_sixtyfourths(-1).to_bits(), 0x3fff_a7c1_819e_90d8);
        assert_eq!(two_to_the_sixtyfourths(-64).to_bits(), 1.0_f64.to_bits());
    }
}
