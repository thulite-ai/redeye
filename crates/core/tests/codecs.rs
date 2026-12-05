//! The policy IR's codec: an IR whose annotator would unlock an effect it is
//! itself permitted neither encodes nor decodes, and the unlocking
//! annotators are permits against the required effects.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "a test reports by panicking - that is what the harness is for"
)]

use redeye_core::appa::import;
use redeye_core::ir::PolicyIr;
use redeye_core::name::Name;
use redeye_core::wire::WireError;

/// Where `needle` sits in `haystack`, which holds it exactly once.
fn only(haystack: &[u8], needle: &[u8]) -> usize {
    let found: Vec<usize> = haystack
        .windows(needle.len())
        .enumerate()
        .filter(|(_, window)| *window == needle)
        .map(|(at, _)| at)
        .collect();
    assert_eq!(found.len(), 1, "{found:?}");
    found[0]
}

/// The IR holds the importer's rule: an answer may emit any effect its
/// annotator is permitted, and a recorded effect satisfies a contract's
/// `requires.effects_contains`, so an IR whose annotator is permitted a
/// required effect neither encodes, nor has a digest, nor decodes.
#[test]
fn an_ir_whose_annotator_is_permitted_a_required_effect_neither_encodes_nor_decodes() {
    let name = |text: &str| Name::new(text).unwrap();
    // Listed: the annotator is permitted `paie`, one letter from the `paid`
    // a contract requires.
    let clean = import(
        b"[policy]\nversion = 2\n\
          [[policy.annotator]]\nname = \"clef\"\neffects = [\"paie\"]\n\
          [[policy.tool]]\nname = \"mcp/pay/refund\"\n\
          requires = { effects = { contains = [\"paid\"] } }\n\
          [[policy.tool]]\nname = \"*\"\nannotator = \"clef\"\n",
    )
    .unwrap()
    .ir;
    let bytes = clean.encode().unwrap();
    assert_eq!(PolicyIr::decode(&bytes).unwrap(), clean);
    assert!(clean.digest().is_ok());
    assert_eq!(clean.required_effects(), [name("paid")]);
    assert_eq!(clean.unlocking_annotators(), []);
    for permitted in [
        Some(vec![name("paid")]),
        Some(vec![name("flagged"), name("paid")]),
        None,
    ] {
        let mut broken = clean.clone();
        broken.annotators[0].effects = permitted;
        assert_eq!(broken.unlocking_annotators(), [(0, name("paid"))]);
        assert_eq!(broken.encode(), Err(WireError::Reserved));
        assert_eq!(broken.digest(), Err(WireError::Reserved));
    }
    // The same in bytes: the annotator's listed effect, patched to the
    // required one, is refused by the reader.
    let at = only(&bytes, b"paie");
    let mut patched = bytes.clone();
    patched[at + 3] = b'd';
    assert_eq!(PolicyIr::decode(&patched), Err(WireError::Reserved));
    // The patch is that name and nothing else: another letter reads back.
    let mut other = bytes.clone();
    other[at + 3] = b'f';
    let mut renamed = clean.clone();
    renamed.annotators[0].effects = Some(vec![name("paif")]);
    assert_eq!(PolicyIr::decode(&other).unwrap(), renamed);

    // Omitted: the annotator is permitted every declared effect, so it is
    // clean only while no contract requires one. Here `paid` is excluded.
    let open = import(
        b"[policy]\nversion = 2\n\
          [[policy.annotator]]\nname = \"clef\"\n\
          [[policy.tool]]\nname = \"mcp/pay/charge\"\n\
          requires = { effects = { excludes = [\"paid\"] } }\n",
    )
    .unwrap()
    .ir;
    let bytes = open.encode().unwrap();
    assert_eq!(PolicyIr::decode(&bytes).unwrap(), open);
    // A contract writes `effects_contains` and then `effects_excludes`, each
    // a count and its names. Move `paid` from the second list to the first.
    let before = [0, 0, 1, 0, 4, 0, b'p', b'a', b'i', b'd'];
    let after = [1, 0, 4, 0, b'p', b'a', b'i', b'd', 0, 0];
    let moved = |bytes: &[u8]| {
        let at = only(bytes, &before);
        let mut patched = bytes.to_vec();
        patched[at..at + after.len()].copy_from_slice(&after);
        patched
    };
    assert_eq!(PolicyIr::decode(&moved(&bytes)), Err(WireError::Reserved));
    let mut broken = open.clone();
    let requires = &mut broken.contracts[0].requires;
    requires.effects_contains = core::mem::take(&mut requires.effects_excludes);
    assert_eq!(broken.encode(), Err(WireError::Reserved));
    assert_eq!(broken.digest(), Err(WireError::Reserved));
    // The move alone is well formed: with the annotator's effects listed
    // empty, the same patch reads back as the same hand-built contract.
    let mut listed = open.clone();
    listed.annotators[0].effects = Some(vec![]);
    let mut narrowed = broken.clone();
    narrowed.annotators[0].effects = Some(vec![]);
    assert_eq!(
        PolicyIr::decode(&moved(&listed.encode().unwrap())).unwrap(),
        narrowed
    );
    assert_eq!(
        PolicyIr::decode(&narrowed.encode().unwrap()).unwrap(),
        narrowed
    );
}

/// The check behind the refusals: the required effects are every contract's
/// `effects_contains` and nothing else, and each annotator that is
/// permitted one is named once, in annotator order, with the first of its
/// permitted effects that is required. It is `permits` against the required
/// effects, for every annotator, bound or not.
#[test]
fn the_unlocking_annotators_are_permits_against_the_required_effects() {
    let name = |text: &str| Name::new(text).unwrap();
    let names = |texts: &[&str]| -> Vec<Name> { texts.iter().map(|text| name(text)).collect() };
    // Three annotators that permit nothing, none of them bound; two plain
    // contracts that require effects; one that only excludes and emits.
    let mut ir = import(
        b"[policy]\nversion = 2\n\
          [[policy.annotator]]\nname = \"a\"\neffects = []\n\
          [[policy.annotator]]\nname = \"b\"\neffects = []\n\
          [[policy.annotator]]\nname = \"c\"\neffects = []\n\
          [[policy.tool]]\nname = \"mcp/pay/refund\"\n\
          requires = { effects = { contains = [\"paid\", \"shipped\"] } }\n\
          [[policy.tool]]\nname = \"mcp/pay/close\"\n\
          requires = { effects = { contains = [\"audited\", \"paid\"] } }\n\
          [[policy.tool]]\nname = \"mcp/pay/charge\"\n\
          requires = { effects = { excludes = [\"sent\"] } }\neffects = [\"read\"]\n",
    )
    .unwrap()
    .ir;
    assert_eq!(
        ir.required_effects(),
        names(&["audited", "paid", "shipped"])
    );
    assert_eq!(ir.unlocking_annotators(), []);
    // The first offending effect is the first in sorted order, whatever
    // order the annotator lists them in; an excluded or emitted effect is
    // never one.
    ir.annotators[0].effects = Some(names(&["sent", "shipped", "read", "audited"]));
    ir.annotators[1].effects = Some(names(&["read", "sent"]));
    ir.annotators[2].effects = None;
    assert_eq!(
        ir.unlocking_annotators(),
        [(0, name("audited")), (2, name("audited"))]
    );
    ir.annotators[1].effects = Some(names(&["paid", "paid"]));
    ir.annotators[2].effects = Some(names(&["zeta"]));
    assert_eq!(
        ir.unlocking_annotators(),
        [(0, name("audited")), (1, name("paid"))]
    );
    // Against `permits`, by hand, for every annotator.
    let required = ir.required_effects();
    let by_hand: Vec<(u16, Name)> = (0u16..3)
        .filter_map(|index| {
            let permitted = ir.permits(index).unwrap().effects;
            let first = permitted
                .into_iter()
                .find(|effect| required.contains(effect))?;
            Some((index, first))
        })
        .collect();
    assert_eq!(ir.unlocking_annotators(), by_hand);
    // No required effect, no offender: an unrestricted annotator is clean.
    for contract in &mut ir.contracts {
        contract.requires.effects_contains.clear();
    }
    ir.annotators[2].effects = None;
    assert_eq!(ir.required_effects(), []);
    assert_eq!(ir.unlocking_annotators(), []);
    assert!(ir.encode().is_ok());
}
