//! Import: the supported profile reads exactly what it names, and every
//! other construct is refused by its own name and path; every bound is
//! refused on its far side and read on its near side.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::too_many_lines,
    reason = "a test reports by panicking - that is what the harness is for"
)]

use std::fmt::Write as _;

use redeye_core::appa::{RefusalKind, import, parse_tool_name};
use redeye_core::bounds::{
    CONTRACTS_MAX, HINT_CHARS_MAX, LIST_ENTRIES_MAX, NAME_BYTES_MAX, POLICY_DEPTH_MAX,
    POLICY_NODES_MAX, POLICY_SOURCE_BYTES_MAX, POLICY_STRING_BYTES_MAX, SELECTORS_MAX,
    TRUST_RANKS_MAX,
};
use redeye_core::eval::{ArgValue, Argument, Call, Selected, select};
use redeye_core::flow::{Audience, AudienceEntry, Base, Rank};
use redeye_core::hash::digest;
use redeye_core::ir::{
    Contract, PROFILE_APPA_STATIC_V1, Pattern, PatternToken, PolicyIr, Selector,
};
use redeye_core::name::Name;
use redeye_core::toml::TomlErrorKind;
use redeye_core::wire::WireError;

const SUPPORTED: &str = include_str!("fixtures/supported.toml");
const DIFFERENTIAL: &str = include_str!("fixtures/differential.toml");

fn refused(src: &str) -> Vec<(RefusalKind, String)> {
    match import(src.as_bytes()) {
        Ok(imported) => panic!("imported: {:?}", imported.report),
        Err(failure) => failure
            .refusals
            .into_iter()
            .map(|refusal| (refusal.kind, refusal.path))
            .collect(),
    }
}

fn refuses(src: &str, kind: RefusalKind, path: &str) {
    let found = refused(src);
    assert!(
        found.iter().any(|(k, p)| *k == kind && p == path),
        "wanted {} at {path}, found {found:?}",
        kind.name()
    );
}

fn policy(body: &str) -> String {
    format!("[policy]\nversion = 2\n{body}")
}

#[test]
fn the_supported_fixture_imports_with_its_report() {
    let imported = import(SUPPORTED.as_bytes()).unwrap();
    let ir = &imported.ir;
    let report = &imported.report;
    assert_eq!(report.profile, PROFILE_APPA_STATIC_V1);
    assert_eq!(report.ranks, 3);
    assert_eq!(report.contracts, 5);
    assert_eq!(report.annotated, 1);
    assert!(report.wildcard);
    assert_eq!(report.annotators, 1);
    assert_eq!(
        report.metadata,
        vec!["policy.tool[0].description", "policy.tool[0].tags"]
    );
    assert_eq!(ir.wildcard, Some(0));
    let read = &ir.contracts[0];
    assert_eq!(read.tool.as_str(), "mcp/mail/read_inbox");
    assert_eq!(
        read.delta.audience,
        Some(Audience::Bounded {
            base: Base::SelfOnly,
            readers: vec![]
        })
    );
    assert_eq!(read.delta.trust, Some(Rank(0)));
    let send = &ir.contracts[1];
    assert_eq!(send.selectors.len(), 1);
    assert_eq!(send.selectors[0].argument.as_str(), "to");
    assert_eq!(send.requires.audience, vec![AudienceEntry::Internal]);
    assert_eq!(send.requires.trust, Some(Rank(1)));
    assert_eq!(send.requires.attention[0].as_str(), "confirm_send");
    let fallback = &ir.contracts[2];
    assert_eq!(fallback.requires.effects_excludes[0].as_str(), "sent_mail");
    assert_eq!(fallback.requires.trust, Some(Rank(2)));
    let attach = &ir.contracts[3];
    assert!(attach.forwards.audience.is_some());
    assert_eq!(ir.contracts[4].annotator, Some(0));
    assert_eq!(ir.annotators[0].ranks, Some(vec![Rank(0), Rank(1)]));
    // An omitted permit is not an empty one, and both read
    // back from the IR as they were imported.
    let permits = |body: &str| {
        let ir = import(policy(&format!("[[policy.annotator]]\nname = \"a\"\n{body}")).as_bytes())
            .unwrap()
            .ir;
        assert_eq!(PolicyIr::decode(&ir.encode().unwrap()).unwrap(), ir);
        ir.annotators[0].clone()
    };
    let omitted = permits("");
    assert_eq!(
        (
            omitted.ranks,
            omitted.audiences,
            omitted.marks,
            omitted.effects
        ),
        (None, None, None, None)
    );
    let empty = permits("ranks = []\naudiences = []\nmarks = []\neffects = []\n");
    assert_eq!(
        (empty.ranks, empty.audiences, empty.marks, empty.effects),
        (Some(vec![]), Some(vec![]), Some(vec![]), Some(vec![]))
    );
    // The IR's bytes are the FlowPolicyIR object: they read back exactly,
    // and the digest the report names is theirs.
    let bytes = ir.encode().unwrap();
    assert_eq!(PolicyIr::decode(&bytes).unwrap(), *ir);
    assert_eq!(ir.digest().unwrap(), report.ir);
    // The same source imports to the same IR; a changed source does not.
    assert_eq!(import(SUPPORTED.as_bytes()).unwrap().report.ir, report.ir);
    let changed = SUPPORTED.replace("\"reviewed\"\n", "\"trusted\"\n");
    if let Ok(other) = import(changed.as_bytes()) {
        assert_ne!(other.report.ir, report.ir);
    }
}

#[test]
fn the_default_trust_chain_is_suspicious_then_trusted() {
    let imported = import(policy("").as_bytes()).unwrap();
    let names: Vec<&str> = imported.ir.trust_chain.iter().map(Name::as_str).collect();
    assert_eq!(names, ["suspicious", "trusted"]);
    assert_eq!(imported.ir.contracts, [] as [Contract; 0]);
    assert_eq!(imported.ir.wildcard, None);
}

#[test]
fn policy_versions_other_than_two_are_refused() {
    refuses(
        "[policy]\nversion = 1\n",
        RefusalKind::PolicyVersion,
        "policy.version",
    );
    refuses(
        "[policy]\nversion = 3\n",
        RefusalKind::PolicyVersion,
        "policy.version",
    );
    refuses("[policy]\n", RefusalKind::PolicyVersion, "policy.version");
    refuses(
        "[policy]\nversion = \"2\"\n",
        RefusalKind::PolicyVersion,
        "policy.version",
    );
    refuses("", RefusalKind::MissingField, "policy");
}

#[test]
fn unsupported_extensions_are_refused_by_name() {
    refuses(
        &format!("include = [\"battery.toml\"]\n{}", policy("")),
        RefusalKind::UnsupportedExtension,
        "include",
    );
    refuses(
        &format!("{}[aliases.mcp]\nmail = \"x\"\n", policy("")),
        RefusalKind::UnsupportedExtension,
        "aliases",
    );
    for section in ["audience", "deployment", "sanitizer", "authority"] {
        let src = policy(&format!("[policy.{section}]\nx = 1\n"));
        refuses(
            &src,
            RefusalKind::UnsupportedExtension,
            &format!("policy.{section}"),
        );
    }
    refuses(
        &policy("[[policy.tool]]\nname = \"mcp/a/b\"\nserver = \"s\"\n"),
        RefusalKind::UnsupportedExtension,
        "policy.tool[0].server",
    );
    refuses(
        &policy(
            "[[policy.annotator]]\nname = \"c\"\ninputs = { subject = \"$tool_call.arguments.id\" }\n",
        ),
        RefusalKind::UnsupportedExtension,
        "policy.annotator[0].inputs",
    );
}

#[test]
fn external_adapters_are_refused_and_nothing_runs() {
    refuses(
        &format!(
            "{}[externals.annotators.clef]\ncommand = [\"/bin/sh\", \"-c\", \"touch /tmp/redeye-ran\"]\n",
            policy("")
        ),
        RefusalKind::ExternalAdapter,
        "externals",
    );
    refuses(
        &format!(
            "{}[externals.llm]\nurl = \"https://example.com\"\n",
            policy("")
        ),
        RefusalKind::ExternalAdapter,
        "externals",
    );
    refuses(
        &policy("[[policy.annotator]]\nname = \"c\"\nbuiltin = \"jev\"\n"),
        RefusalKind::ExternalAdapter,
        "policy.annotator[0].builtin",
    );
    // Import is a data operation: the crate has no process, file or network
    // access to run anything with (no_std, sans-IO), and the file the
    // command above names was never created.
    assert!(!std::path::Path::new("/tmp/redeye-ran").exists());
}

#[test]
fn schemas_unknown_fields_and_wrong_types_are_refused() {
    refuses(
        &policy("[[policy.tool]]\nname = \"mcp/a/b\"\nparameters = { type = \"object\" }\n"),
        RefusalKind::UnsupportedSchema,
        "policy.tool[0].parameters",
    );
    refuses(
        &policy("[[policy.tool]]\nname = \"mcp/a/b\"\nrequirez = 1\n"),
        RefusalKind::UnknownField,
        "policy.tool[0].requirez",
    );
    refuses(
        &policy("colour = 1\n"),
        RefusalKind::UnknownField,
        "policy.colour",
    );
    refuses(
        &format!("{}\n[other]\nx = 1\n", policy("")),
        RefusalKind::UnknownField,
        "other",
    );
    refuses(
        &policy(
            "[[policy.tool]]\nname = \"mcp/a/b\"\nrequires = { audience = { excludes = [\"public\"] } }\n",
        ),
        RefusalKind::UnknownField,
        "policy.tool[0].requires.audience.excludes",
    );
    refuses(
        &policy(
            "[[policy.tool]]\nname = \"mcp/a/b\"\nrequires = { effects = { only_once = [\"x\"] } }\n",
        ),
        RefusalKind::UnknownField,
        "policy.tool[0].requires.effects.only_once",
    );
    refuses(
        &policy(
            "[[policy.tool]]\nname = \"mcp/a/b\"\ndelta = { audience = [\"self\"], label = \"x\" }\n",
        ),
        RefusalKind::UnknownField,
        "policy.tool[0].delta.label",
    );
    refuses(
        &policy("[[policy.tool]]\nname = \"mcp/a/b\"\neffects = \"sent\"\n"),
        RefusalKind::WrongType,
        "policy.tool[0].effects",
    );
    refuses(
        &policy("[[policy.tool]]\nname = 7\n"),
        RefusalKind::WrongType,
        "policy.tool[0].name",
    );
    refuses(
        &policy("[[policy.tool]]\neffects = []\n"),
        RefusalKind::MissingField,
        "policy.tool[0].name",
    );
}

#[test]
fn ranks_and_audiences_are_resolved_or_refused() {
    refuses(
        &policy("[[policy.tool]]\nname = \"mcp/a/b\"\nrequires.trust = \"divine\"\n"),
        RefusalKind::UnknownRank,
        "policy.tool[0].requires.trust",
    );
    refuses(
        &policy("trust_chain = [\"low\", \"low\"]\n"),
        RefusalKind::DuplicateRank,
        "policy.trust_chain[1]",
    );
    refuses(
        &policy("trust_chain = []\n"),
        RefusalKind::WrongType,
        "policy.trust_chain",
    );
    for group in [
        "@oncall",
        "@slack:user-group/oncall",
        "$tool_call.arguments.to",
    ] {
        refuses(
            &policy(&format!(
                "[[policy.tool]]\nname = \"mcp/a/b\"\ndelta = {{ audience = [\"{group}\"] }}\n"
            )),
            RefusalKind::UnsupportedAudience,
            "policy.tool[0].delta.audience[0]",
        );
    }
    refuses(
        &policy(
            "[[policy.tool]]\nname = \"mcp/a/b\"\ndelta = { audience = [\"public\", \"self\"] }\n",
        ),
        RefusalKind::AudienceMix,
        "policy.tool[0].delta.audience",
    );
    refuses(
        &policy(
            "[[policy.tool]]\nname = \"mcp/a/b\"\ndelta = { audience = [\"self\", \"internal\"] }\n",
        ),
        RefusalKind::AudienceMix,
        "policy.tool[0].delta.audience",
    );
    refuses(
        &policy("[[policy.tool]]\nname = \"mcp/a/b\"\nforwards = { audience = [] }\n"),
        RefusalKind::EmptyAudience,
        "policy.tool[0].forwards.audience",
    );
}

#[test]
fn the_wildcard_names_an_annotator_and_nothing_else() {
    let annotator = "[[policy.annotator]]\nname = \"clef\"\n";
    refuses(
        &policy("[[policy.tool]]\nname = \"*\"\n"),
        RefusalKind::WildcardShape,
        "policy.tool[0]",
    );
    for field in [
        "delta = { trust = \"suspicious\" }",
        "requires = { trust = \"trusted\" }",
        "effects = [\"x\"]",
        "description = \"d\"",
        "forwards = { audience = [\"self\"] }",
    ] {
        let key = field.split(' ').next().unwrap();
        refuses(
            &policy(&format!(
                "{annotator}[[policy.tool]]\nname = \"*\"\nannotator = \"clef\"\n{field}\n"
            )),
            RefusalKind::WildcardShape,
            &format!("policy.tool[0].{key}"),
        );
    }
    refuses(
        &policy(&format!(
            "{annotator}[[policy.tool]]\nname = \"*\"\nannotator = \"clef\"\n[[policy.tool]]\nname = \"*\"\nannotator = \"clef\"\n"
        )),
        RefusalKind::DuplicateWildcard,
        "policy.tool[1]",
    );
    refuses(
        &policy("[[policy.tool]]\nname = \"*\"\nannotator = \"ghost\"\n"),
        RefusalKind::UnknownAnnotator,
        "policy.tool[0].annotator",
    );
    refuses(
        &policy(&format!("{annotator}{annotator}")),
        RefusalKind::DuplicateAnnotator,
        "policy.annotator[1].name",
    );
}

/// Case C10: `OpenAPPA` allows "only one source of contract
/// rules"; a static `delta`, `forwards`, `requires` or `effects` beside an
/// `annotator` is a load error there, so this profile refuses each by name
/// at its own key, and the IR neither writes nor reads such a contract. The
/// reserved `blocked` mark, which denies with no remedy there, is refused
/// rather than read as an approvable mark. Each used to import.
#[test]
fn an_annotated_contract_takes_no_static_rules_and_blocked_is_reserved() {
    let annotator = "[[policy.annotator]]\nname = \"clef\"\n";
    for rule in [
        "delta = { trust = \"suspicious\" }",
        "forwards = { audience = [\"internal\"] }",
        "requires = { trust = \"trusted\" }",
        "requires.trust = \"trusted\"",
        "requires = {}",
        "effects = [\"flagged\"]",
    ] {
        let key = rule.split([' ', '.']).next().unwrap();
        for order in [
            format!("annotator = \"clef\"\n{rule}\n"),
            format!("{rule}\nannotator = \"clef\"\n"),
        ] {
            refuses(
                &policy(&format!(
                    "{annotator}[[policy.tool]]\nname = \"mcp/a/b\"\n{order}"
                )),
                RefusalKind::RulesWithAnnotator,
                &format!("policy.tool[0].{key}"),
            );
        }
    }
    // Every static rule is refused, each at its key.
    let all = refused(&policy(&format!(
        "{annotator}[[policy.tool]]\nname = \"mcp/a/b\"\nannotator = \"clef\"\n\
         delta = {{ trust = \"suspicious\" }}\nforwards = {{ trust = \"suspicious\" }}\n\
         requires = {{ trust = \"trusted\" }}\neffects = [\"flagged\"]\n"
    )));
    assert_eq!(all.len(), 4, "{all:?}");
    assert!(
        all.iter()
            .all(|(kind, _)| *kind == RefusalKind::RulesWithAnnotator)
    );
    assert_eq!(
        RefusalKind::RulesWithAnnotator.name(),
        "rules-with-annotator"
    );
    // Static rules alone, and an annotator alone, still import.
    let plain = import(
        policy(&format!(
            "{annotator}[[policy.tool]]\nname = \"mcp/a/b\"\nannotator = \"clef\"\n\
             [[policy.tool]]\nname = \"mcp/a/c\"\ndelta = {{ trust = \"suspicious\" }}\n\
             effects = [\"flagged\"]\n"
        ))
        .as_bytes(),
    )
    .unwrap()
    .ir;
    // The IR holds the same rule: a hand-built mixed contract neither
    // encodes nor, spliced into canonical bytes, decodes.
    assert!(plain.contracts.iter().all(Contract::one_rule_source));
    let rules: [fn(&mut Contract); 4] = [
        |c| c.delta.trust = Some(Rank(0)),
        |c| c.forwards.trust = Some(Rank(0)),
        |c| c.requires.attention = vec![Name::new("confirm").unwrap()],
        |c| c.effects = vec![Name::new("flagged").unwrap()],
    ];
    for add in rules {
        let mut mixed = plain.clone();
        add(&mut mixed.contracts[0]);
        assert!(!mixed.contracts[0].one_rule_source());
        assert_eq!(mixed.encode(), Err(WireError::Reserved));
    }
    let canonical = plain.encode().unwrap();
    // The last contract's annotator option (0) and the wildcard's (0) end
    // the bytes: give that contract, which has static rules, annotator 0.
    assert_eq!(canonical[canonical.len() - 2..], [0, 0]);
    let mut spliced = canonical[..canonical.len() - 2].to_vec();
    spliced.extend_from_slice(&[1, 0, 0, 0]);
    assert_eq!(PolicyIr::decode(&spliced), Err(WireError::Reserved));
    let mut kept = canonical[..canonical.len() - 2].to_vec();
    kept.extend_from_slice(&[0, 0]);
    assert_eq!(PolicyIr::decode(&kept).unwrap(), plain);
    // The reserved mark, wherever a mark is declared.
    refuses(
        &policy(
            "[[policy.tool]]\nname = \"mcp/a/b\"\nrequires = { attention = [\"ok\", \"blocked\"] }\n",
        ),
        RefusalKind::ReservedMark,
        "policy.tool[0].requires.attention[1]",
    );
    refuses(
        &policy("[[policy.annotator]]\nname = \"clef\"\nmarks = [\"blocked\"]\n"),
        RefusalKind::ReservedMark,
        "policy.annotator[0].marks[0]",
    );
    assert_eq!(RefusalKind::ReservedMark.name(), "reserved-mark");
}

#[test]
fn tool_identities_and_selectors_are_canonical() {
    assert_eq!(
        parse_tool_name("appa/execute_remedy_plan"),
        Err(RefusalKind::ReservedTool)
    );
    for bad in [
        "send_email",
        "mcp/mail",
        "smtp/mail/send",
        "mcp//send",
        "mcp/mail/send/extra",
        "mcp/ma il/send",
    ] {
        assert_eq!(parse_tool_name(bad), Err(RefusalKind::BadToolId), "{bad}");
    }
    for bad in [
        "mcp/mail/send(",
        "mcp/mail/send()",
        "mcp/mail/send(to)",
        "mcp/mail/send(to:a,to:b)",
        r"mcp/mail/send(to:\q)",
        "mcp/mail/send(to:a))",
    ] {
        assert_eq!(parse_tool_name(bad), Err(RefusalKind::BadSelector), "{bad}");
    }
    let (tool, selectors) = parse_tool_name(r"host/files/write(path:/a\,b\)*,mode:w)").unwrap();
    assert_eq!(tool.as_str(), "host/files/write");
    assert_eq!(selectors.len(), 2);
    assert!(selectors[0].pattern.matches(b"/a,b)anything"));
    assert!(!selectors[0].pattern.matches(b"/a,c)"));
    assert_eq!(selectors[0].pattern.source(), r"/a\,b\)*");
    let many: Vec<String> = (0..=SELECTORS_MAX).map(|i| format!("a{i}:x")).collect();
    assert_eq!(
        parse_tool_name(&format!("mcp/a/b({})", many.join(","))),
        Err(RefusalKind::Bound)
    );
    assert!(parse_tool_name(&format!("mcp/a/b({})", many[1..].join(","))).is_ok());
    refuses(
        &policy("[[policy.tool]]\nname = \"appa/execute_remedy_plan\"\n"),
        RefusalKind::ReservedTool,
        "policy.tool[0].name",
    );
}

/// a UTF-8 selector means the same after the IR is encoded
/// and read back as it did when imported. The restrictive first rule must
/// keep matching `/privé/key`; if its bytes drifted, the permissive successor
/// would be selected instead, so it stays in the policy as the witness.
#[test]
fn a_utf8_selector_keeps_its_meaning_through_the_ir() {
    let src = policy(concat!(
        "[[policy.tool]]\n",
        "name = \"host/files/read(path:/privé/*)\"\n",
        "delta = { audience = [\"self\"] }\n",
        "[[policy.tool]]\n",
        "name = \"host/files/read\"\n",
        "delta = { audience = [\"public\"] }\n",
    ));
    let imported = import(src.as_bytes()).unwrap().ir;
    let arguments = [Argument {
        name: "path",
        value: ArgValue::Str("/privé/key"),
    }];
    let read = Call {
        tool: "host/files/read",
        arguments: &arguments,
    };
    let other = [Argument {
        name: "path",
        value: ArgValue::Str("/public/key"),
    }];
    let elsewhere = Call {
        tool: "host/files/read",
        arguments: &other,
    };
    assert_eq!(select(&imported, &read), Ok(Selected::Contract(0)));
    assert_eq!(select(&imported, &elsewhere), Ok(Selected::Contract(1)));
    assert_eq!(
        imported.contracts[0].selectors[0].pattern.source(),
        "/privé/*"
    );
    // Round after round: the same bytes, the same digest, the same IR, and
    // the same contract selected.
    let bytes = imported.encode().unwrap();
    let digest = imported.digest().unwrap();
    let mut ir = imported.clone();
    for round in 0..3 {
        let read_back = PolicyIr::decode(&ir.encode().unwrap()).unwrap();
        assert_eq!(read_back, imported, "round {round}");
        assert_eq!(read_back.encode().unwrap(), bytes, "round {round}");
        assert_eq!(read_back.digest().unwrap(), digest, "round {round}");
        assert_eq!(select(&read_back, &read), Ok(Selected::Contract(0)));
        assert_eq!(select(&read_back, &elsewhere), Ok(Selected::Contract(1)));
        ir = read_back;
    }
    // Escapes beside multi-byte text keep both meanings.
    let (_, selectors) = parse_tool_name(r"host/files/read(path:/é\,ü\*\\*)").unwrap();
    let pattern = &selectors[0].pattern;
    assert_eq!(pattern.source(), r"/é\,ü\*\\*");
    assert_eq!(Pattern::parse(&pattern.source()).unwrap(), *pattern);
    assert!(pattern.matches("/é,ü*\\tail".as_bytes()));
    assert!(!pattern.matches("/e,ü*\\tail".as_bytes()));
    // A pattern no UTF-8 text can spell is never encoded into an IR that
    // would read back as something else.
    let mut forged = imported.clone();
    forged.contracts[0].selectors = vec![Selector {
        argument: Name::new("path").unwrap(),
        pattern: Pattern(vec![PatternToken::Byte(0xc3), PatternToken::Star]),
    }];
    assert_eq!(forged.encode(), Err(WireError::Name));
}

#[test]
fn toml_outside_the_subset_is_refused_with_its_line() {
    let cases = [
        (
            "[policy]\nversion = 2\nversion = 2\n",
            TomlErrorKind::DuplicateKey,
            "line 3",
        ),
        (
            "[policy]\nversion = 2\n[policy]\n",
            TomlErrorKind::DuplicateKey,
            "line 3",
        ),
        (
            "[policy]\nversion = 2.0\n",
            TomlErrorKind::Unsupported,
            "line 2",
        ),
        (
            "[policy]\nversion = 2026-10-21\n",
            TomlErrorKind::Unsupported,
            "line 2",
        ),
        (
            "[policy]\nversion = 0x2\n",
            TomlErrorKind::Unsupported,
            "line 2",
        ),
        (
            "[policy]\nversion = 2\nx = \"\"\"multi\"\"\"\n",
            TomlErrorKind::Unsupported,
            "line 3",
        ),
        (
            "[policy]\nversion = 2\nx = '''multi'''\n",
            TomlErrorKind::Unsupported,
            "line 3",
        ),
        (
            "[policy]\nversion = inf\n",
            TomlErrorKind::Unsupported,
            "line 2",
        ),
        ("[policy\n", TomlErrorKind::Syntax, "line 1"),
        ("[policy]\nversion 2\n", TomlErrorKind::Syntax, "line 2"),
        ("[policy]\nx = \"\\q\"\n", TomlErrorKind::Syntax, "line 2"),
        ("[policy]\nx = [1, 2\n", TomlErrorKind::Syntax, "line 3"),
        ("[policy]\nx = { a = 1\n", TomlErrorKind::Syntax, "line 2"),
    ];
    for (src, kind, path) in cases {
        refuses(src, RefusalKind::Toml(kind), path);
    }
    assert_eq!(
        refused("\u{feff}[policy]")[0].0,
        RefusalKind::Toml(TomlErrorKind::Syntax)
    );
    match import(&[0xff, 0xfe]) {
        Err(failure) => assert!(failure.has(RefusalKind::Toml(TomlErrorKind::NotUtf8))),
        Ok(_) => panic!("read invalid UTF-8"),
    }
}

/// This process's peak resident set in KiB (Linux's `VmHWM`), or `None`
/// where the kernel does not report one.
fn peak_resident_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?;
    line.trim().strip_suffix("kB")?.trim().parse().ok()
}

/// a source past its bound is refused before a byte of it is
/// copied or hashed. The importer used to copy and digest the whole input
/// first, so a caller's oversized input cost its own size in memory and
/// work before the named refusal.
#[test]
fn an_oversized_source_is_refused_before_it_is_copied_or_hashed() {
    for len in [POLICY_SOURCE_BYTES_MAX + 1, 128 << 20] {
        // Zeroed, so its pages stay unbacked until written: a copy would
        // write a fresh buffer of `len` bytes, and the peak would show it.
        let src = vec![0u8; len];
        let before = peak_resident_kib();
        assert!(before.is_some() || !cfg!(target_os = "linux"));
        let failure = import(&src).unwrap_err();
        if let (Some(before), Some(after)) = (before, peak_resident_kib()) {
            let grew = after.saturating_sub(before);
            // 32 MiB of test slack in KiB, far below the 128 MiB a copy writes
            assert!(grew < 32 * 1024, "{len} bytes grew the peak by {grew} KiB");
        }
        let refusals: Vec<(RefusalKind, &str)> = failure
            .refusals
            .iter()
            .map(|refusal| (refusal.kind, refusal.path.as_str()))
            .collect();
        assert_eq!(
            refusals,
            [(RefusalKind::Toml(TomlErrorKind::TooLarge), "line 0")]
        );
        assert!(!failure.more);
        assert_eq!(failure.source, None, "no digest of {len} bytes was taken");
    }
    // Inside the bound, a refusal still names the source: the framed
    // content digest of the PolicySource tag byte and the bytes, as before.
    let src = policy("[[policy.tool]]\nname = \"bad\"\n");
    let failure = import(src.as_bytes()).unwrap_err();
    let mut framed = vec![0x51];
    framed.extend_from_slice(src.as_bytes());
    assert_eq!(failure.source, Some(digest(1, &framed)));
    let at = format!(
        "{}{}",
        policy(""),
        "#".repeat(POLICY_SOURCE_BYTES_MAX - policy("").len())
    );
    let imported = import(at.as_bytes()).unwrap();
    let mut framed = vec![0x51];
    framed.extend_from_slice(at.as_bytes());
    assert_eq!(imported.report.source, digest(1, &framed));
}

#[test]
fn every_import_bound_refuses_past_and_reads_at_its_figure() {
    // The source, judged before a byte is read.
    let mut at = policy("");
    at.push_str(&"#".repeat(POLICY_SOURCE_BYTES_MAX - at.len()));
    assert!(import(at.as_bytes()).is_ok());
    at.push('#');
    refuses(&at, RefusalKind::Toml(TomlErrorKind::TooLarge), "line 0");
    // Depth: dotted headers and nested arrays.
    let deep = |levels: usize| {
        let keys: Vec<String> = (0..levels).map(|i| format!("k{i}")).collect();
        format!("{}[{}]\n", policy(""), keys.join("."))
    };
    refuses(
        &deep(POLICY_DEPTH_MAX + 1),
        RefusalKind::Toml(TomlErrorKind::TooDeep),
        "line 3",
    );
    refuses(&deep(POLICY_DEPTH_MAX), RefusalKind::UnknownField, "k0");
    let nested = |levels: usize| {
        policy(&format!(
            "x = {}{}\n",
            "[".repeat(levels),
            "]".repeat(levels)
        ))
    };
    refuses(
        &nested(POLICY_DEPTH_MAX + 1),
        RefusalKind::Toml(TomlErrorKind::TooDeep),
        "line 3",
    );
    refuses(
        &nested(POLICY_DEPTH_MAX - 1),
        RefusalKind::UnknownField,
        "policy.x",
    );
    // Nodes: every key, table and value counts.
    let items = |count: usize| policy(&format!("x = [{}]\n", vec!["1"; count].join(",")));
    refuses(
        &items(POLICY_NODES_MAX),
        RefusalKind::Toml(TomlErrorKind::TooManyNodes),
        "line 3",
    );
    refuses(
        &items(POLICY_NODES_MAX - 8),
        RefusalKind::UnknownField,
        "policy.x",
    );
    // One string, and one key.
    let string = |len: usize| policy(&format!("x = \"{}\"\n", "s".repeat(len)));
    refuses(
        &string(POLICY_STRING_BYTES_MAX + 1),
        RefusalKind::Toml(TomlErrorKind::StringTooLong),
        "line 3",
    );
    refuses(
        &string(POLICY_STRING_BYTES_MAX),
        RefusalKind::UnknownField,
        "policy.x",
    );
    let key = |len: usize| policy(&format!("{} = 1\n", "k".repeat(len)));
    refuses(
        &key(NAME_BYTES_MAX + 1),
        RefusalKind::Toml(TomlErrorKind::KeyTooLong),
        "line 3",
    );
    refuses(
        &key(NAME_BYTES_MAX),
        RefusalKind::UnknownField,
        &format!("policy.{}", "k".repeat(NAME_BYTES_MAX)),
    );
    // Ranks.
    let chain = |count: usize| {
        let ranks: Vec<String> = (0..count).map(|i| format!("\"r{i}\"")).collect();
        policy(&format!("trust_chain = [{}]\n", ranks.join(",")))
    };
    refuses(
        &chain(TRUST_RANKS_MAX + 1),
        RefusalKind::Bound,
        "policy.trust_chain",
    );
    assert!(import(chain(TRUST_RANKS_MAX).as_bytes()).is_ok());
    // Contracts.
    let tools = |count: usize| policy(&"[[policy.tool]]\nname = \"mcp/a/b\"\n".repeat(count));
    refuses(&tools(CONTRACTS_MAX + 1), RefusalKind::Bound, "policy.tool");
    assert_eq!(
        import(tools(CONTRACTS_MAX).as_bytes())
            .unwrap()
            .report
            .contracts,
        CONTRACTS_MAX
    );
    // One list.
    let list = |count: usize| {
        let effects: Vec<String> = (0..count).map(|i| format!("\"e{i}\"")).collect();
        policy(&format!(
            "[[policy.tool]]\nname = \"mcp/a/b\"\neffects = [{}]\n",
            effects.join(",")
        ))
    };
    refuses(
        &list(LIST_ENTRIES_MAX + 1),
        RefusalKind::Bound,
        "policy.tool[0].effects",
    );
    assert!(import(list(LIST_ENTRIES_MAX).as_bytes()).is_ok());
    // Distinct effects across the policy.
    let mut spread = String::new();
    for t in 0..5 {
        let effects: Vec<String> = (0..LIST_ENTRIES_MAX)
            .map(|i| format!("\"e{t}_{i}\""))
            .collect();
        write!(
            spread,
            "[[policy.tool]]\nname = \"mcp/a/b{t}\"\neffects = [{}]\n",
            effects.join(",")
        )
        .unwrap();
    }
    refuses(&policy(&spread), RefusalKind::Bound, "policy.tool.effects");
    // The hint, in characters.
    let hint = |count: usize| {
        policy(&format!(
            "[[policy.annotator]]\nname = \"c\"\nhint = \"{}\"\n",
            "é".repeat(count)
        ))
    };
    refuses(
        &hint(HINT_CHARS_MAX + 1),
        RefusalKind::HintTooLong,
        "policy.annotator[0].hint",
    );
    assert!(import(hint(HINT_CHARS_MAX).as_bytes()).is_ok());
}

#[test]
fn an_import_lists_every_refusal_it_found() {
    let src = format!(
        "include = [\"x\"]\n{}[[policy.tool]]\nname = \"bad\"\n[[policy.tool]]\nname = \"mcp/a/b\"\nparameters = {{}}\n",
        policy("colour = 1\n")
    );
    let failure = import(src.as_bytes()).unwrap_err();
    let kinds: Vec<RefusalKind> = failure.refusals.iter().map(|r| r.kind).collect();
    assert_eq!(
        kinds,
        vec![
            RefusalKind::UnsupportedExtension,
            RefusalKind::UnknownField,
            RefusalKind::BadToolId,
            RefusalKind::UnsupportedSchema
        ]
    );
    assert!(!failure.more);
}

#[test]
fn the_ir_reader_refuses_versions_profiles_tears_and_tails() {
    let ir = import(SUPPORTED.as_bytes()).unwrap().ir;
    let bytes = ir.encode().unwrap();
    let mut version = bytes.clone();
    version[0] = 2;
    assert_eq!(PolicyIr::decode(&version), Err(WireError::Reserved));
    let mut profile = bytes.clone();
    profile[1] = 9;
    assert_eq!(PolicyIr::decode(&profile), Err(WireError::Reserved));
    for len in 0..bytes.len() {
        assert!(
            PolicyIr::decode(&bytes[..len]).is_err(),
            "a torn IR at {len} read"
        );
    }
    let mut tail = bytes.clone();
    tail.push(0);
    assert_eq!(PolicyIr::decode(&tail), Err(WireError::Trailing));
    let mut stray = ir.clone();
    stray.wildcard = Some(7);
    assert_eq!(
        PolicyIr::decode(&stray.encode().unwrap()),
        Err(WireError::Reserved)
    );
}

// --- no annotator may be permitted an effect that a contract requires ----
//
// An annotated call's answer may emit any effect its annotator is permitted,
// and a recorded effect satisfies a later contract's
// `requires.effects.contains`. So a policy whose annotator is permitted such
// an effect is refused (`annotator-unlocks`), at that annotator's `effects`.

/// A plain contract that requires the effect `paid`.
const REQUIRES_PAID: &str = "[[policy.tool]]\nname = \"mcp/pay/refund\"\n\
                             requires = { effects = { contains = [\"paid\"] } }\n";

/// One annotator table: its name, and its `effects` line if it lists any.
fn annotator(name: &str, effects: Option<&str>) -> String {
    let effects = effects.map_or_else(String::new, |list| format!("effects = [{list}]\n"));
    format!("[[policy.annotator]]\nname = \"{name}\"\n{effects}")
}

/// An import's refusals by stable name and path, in the order found; none
/// for a policy that imports.
fn named_refusals(src: &str) -> Vec<(&'static str, String)> {
    match import(src.as_bytes()) {
        Ok(_) => Vec::new(),
        Err(failure) => failure
            .refusals
            .into_iter()
            .map(|refusal| (refusal.kind.name(), refusal.path))
            .collect(),
    }
}

/// `annotator-unlocks` at each of `paths`, and nothing else.
fn unlocks(paths: &[&str]) -> Vec<(&'static str, String)> {
    paths
        .iter()
        .map(|path| ("annotator-unlocks", String::from(*path)))
        .collect()
}

fn effects(names: &[&str]) -> Vec<Name> {
    names.iter().map(|name| Name::new(name).unwrap()).collect()
}

#[test]
fn a_listed_effect_that_a_contract_requires_is_refused_at_its_annotator() {
    // Bound as an annotator in use is: to a contract and to the wildcard.
    let bound = "[[policy.tool]]\nname = \"agent/web/fetch\"\nannotator = \"clef\"\n\
                 [[policy.tool]]\nname = \"*\"\nannotator = \"clef\"\n";
    let src = policy(&format!(
        "{}{REQUIRES_PAID}{bound}",
        annotator("clef", Some("\"flagged\", \"paid\""))
    ));
    assert_eq!(
        named_refusals(&src),
        unlocks(&["policy.annotator[0].effects"])
    );
    refuses(
        &src,
        RefusalKind::AnnotatorUnlocks,
        "policy.annotator[0].effects",
    );
    assert!(
        import(src.as_bytes())
            .unwrap_err()
            .has(RefusalKind::AnnotatorUnlocks)
    );
    assert_eq!(RefusalKind::AnnotatorUnlocks.name(), "annotator-unlocks");
    // The path names the annotator that is permitted the effect, not the
    // first one declared.
    let src = policy(&format!(
        "{}{}{REQUIRES_PAID}",
        annotator("clean", Some("\"flagged\"")),
        annotator("clef", Some("\"paid\""))
    ));
    assert_eq!(
        named_refusals(&src),
        unlocks(&["policy.annotator[1].effects"])
    );
}

#[test]
fn an_omitted_effects_is_refused_when_a_contract_requires_an_effect_and_imports_when_none_does() {
    // Omitted, an annotator is permitted every effect the policy declares,
    // the required one among them. It is refused, not quietly narrowed.
    let src = policy(&format!("{}{REQUIRES_PAID}", annotator("clef", None)));
    assert_eq!(
        named_refusals(&src),
        unlocks(&["policy.annotator[0].effects"])
    );
    // No contract requires an effect: the same annotator imports, and is
    // permitted every declared effect as before.
    let src = policy(&format!(
        "{}[[policy.tool]]\nname = \"mcp/pay/charge\"\n\
         requires = {{ effects = {{ excludes = [\"paid\"] }} }}\neffects = [\"paid\"]\n",
        annotator("clef", None)
    ));
    let ir = import(src.as_bytes()).unwrap().ir;
    assert_eq!(ir.annotators[0].effects, None);
    assert_eq!(ir.permits(0).unwrap().effects, effects(&["paid"]));
}

#[test]
fn a_listed_disjoint_effects_imports_and_so_does_an_empty_list() {
    for (list, permitted) in [("\"flagged\"", effects(&["flagged"])), ("", effects(&[]))] {
        let src = policy(&format!("{}{REQUIRES_PAID}", annotator("clef", Some(list))));
        let ir = import(src.as_bytes()).unwrap().ir;
        assert_eq!(ir.annotators[0].effects, Some(permitted.clone()));
        assert_eq!(ir.permits(0).unwrap().effects, permitted);
        assert_eq!(PolicyIr::decode(&ir.encode().unwrap()).unwrap(), ir);
    }
}

#[test]
fn an_effect_that_contracts_only_exclude_or_emit_may_be_permitted() {
    // `read` is only emitted and `sent` only emitted and excluded. Emitting
    // either can only deny more, so the annotator may be permitted both
    // while another contract requires `paid`.
    let others = "[[policy.tool]]\nname = \"mcp/mail/read\"\neffects = [\"read\"]\n\
                  [[policy.tool]]\nname = \"mcp/mail/send\"\n\
                  requires = { effects = { excludes = [\"sent\"] } }\neffects = [\"sent\"]\n";
    let src = policy(&format!(
        "{}{REQUIRES_PAID}{others}",
        annotator("clef", Some("\"read\", \"sent\""))
    ));
    let ir = import(src.as_bytes()).unwrap().ir;
    assert_eq!(ir.permits(0).unwrap().effects, effects(&["read", "sent"]));
    // An effect one contract emits or excludes and another requires is
    // still a required effect.
    let charge = "[[policy.tool]]\nname = \"mcp/pay/charge\"\n\
                  requires = { effects = { excludes = [\"paid\"] } }\neffects = [\"paid\"]\n";
    let src = policy(&format!(
        "{}{REQUIRES_PAID}{charge}",
        annotator("clef", Some("\"paid\""))
    ));
    assert_eq!(
        named_refusals(&src),
        unlocks(&["policy.annotator[0].effects"])
    );
}

#[test]
fn an_annotator_no_contract_binds_is_still_judged() {
    // No tool and no wildcard names `spare`.
    let src = policy(&format!(
        "{}{REQUIRES_PAID}",
        annotator("spare", Some("\"paid\""))
    ));
    assert_eq!(
        named_refusals(&src),
        unlocks(&["policy.annotator[0].effects"])
    );
    // The same policy with nothing permitted imports, and binds nothing.
    let src = policy(&format!("{}{REQUIRES_PAID}", annotator("spare", Some(""))));
    let ir = import(src.as_bytes()).unwrap().ir;
    assert_eq!(ir.wildcard, None);
    assert!(
        ir.contracts
            .iter()
            .all(|contract| contract.annotator.is_none())
    );
}

#[test]
fn two_offending_annotators_give_two_refusals_in_order() {
    let src = policy(&format!(
        "{}{}{}{REQUIRES_PAID}",
        annotator("a", Some("\"paid\"")),
        annotator("b", Some("\"flagged\"")),
        annotator("c", None)
    ));
    assert_eq!(
        named_refusals(&src),
        unlocks(&["policy.annotator[0].effects", "policy.annotator[2].effects"])
    );
    // Each annotator once, however many required effects it is permitted.
    let both = "[[policy.tool]]\nname = \"mcp/pay/refund\"\n\
                requires = { effects = { contains = [\"paid\", \"shipped\"] } }\n";
    let src = policy(&format!(
        "{}{both}",
        annotator("a", Some("\"shipped\", \"paid\""))
    ));
    assert_eq!(
        named_refusals(&src),
        unlocks(&["policy.annotator[0].effects"])
    );
    // A table the import dropped does not move the path: table 0 has no
    // name, and the offending annotator is still table 1.
    let src = policy(&format!(
        "[[policy.annotator]]\nhint = \"nameless\"\n{}{REQUIRES_PAID}",
        annotator("c", None)
    ));
    assert_eq!(
        named_refusals(&src),
        vec![
            ("missing-field", String::from("policy.annotator[0].name")),
            (
                "annotator-unlocks",
                String::from("policy.annotator[1].effects")
            ),
        ]
    );
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

/// The rule refuses; it maps no accepted construct differently. Both
/// fixtures import to the IR digests they had at `92bd5ec332`, measured
/// there before the rule was written, under the same compiler version.
#[test]
fn both_fixtures_import_to_the_ir_digests_they_had() {
    let fixtures = [
        (
            "supported",
            SUPPORTED,
            "ed066f7981426a85dc51c886218a87539776944e0c0c969f2ef26c0033bcd712",
        ),
        (
            "differential",
            DIFFERENTIAL,
            "4e9adf045f1ebb8c819e8180a938e062b0e771c8c6afabb5a8f22d3304fbb6bb",
        ),
    ];
    for (what, src, _) in fixtures {
        let digest = hex(&import(src.as_bytes()).unwrap().report.ir);
        println!("fixture {what} ir digest {digest}");
    }
    for (what, src, held) in fixtures {
        let imported = import(src.as_bytes()).unwrap();
        assert_eq!(hex(&imported.report.ir), held, "{what}");
        assert_eq!(imported.ir.digest().unwrap(), imported.report.ir);
        assert_eq!(imported.report.compiler, 1);
        assert_eq!(
            PolicyIr::decode(&imported.ir.encode().unwrap()).unwrap(),
            imported.ir
        );
    }
}
