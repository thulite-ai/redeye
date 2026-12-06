//! Framing value 1's windows, held against reference windowing cases
//! generated independently from the framing specification. Every length
//! here is synthetic.

#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::panic,
    reason = "a test reports by panicking"
)]

use redeye_core::bounds::model::WINDOWS_MAX;
use redeye_core::bounds::tokenizer::INPUT_BYTES;
use redeye_model::framing::{FramingError, LineIds, TaskMode, TaskRead, frame, windows_needed};
use redeye_model::identity::TrainedProfile;

const CLS: u32 = 900;
const SEP: u32 = 901;

/// One framing reference case.
struct Case {
    name: &'static str,
    window: u32,
    overlap: u32,
    task_max: u32,
    /// The three fixed lines' lengths: `TASK\n`, `\n`, `CONTENT\n`.
    lines: (usize, usize, usize),
    task: Option<usize>,
    body: usize,
    head: usize,
    /// Each window's body range, or `None` for a refused call.
    windows: Option<&'static [(usize, usize)]>,
}

const LINES: (usize, usize, usize) = (5, 1, 8);

/// The reference framing cases, in order. The first is the worked example,
/// whose head of 9 is made of lines of 2, 1 and 3 ids and one task id.
const CASES: [Case; 15] = [
    Case {
        name: "worked-example",
        window: 2048,
        overlap: 64,
        task_max: 384,
        lines: (2, 1, 3),
        task: Some(1),
        body: 5000,
        head: 9,
        windows: Some(&[(0, 2038), (1974, 4012), (3948, 5000)]),
    },
    Case {
        name: "no-task-one-window",
        window: 32,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: None,
        body: 10,
        head: 10,
        windows: Some(&[(0, 10)]),
    },
    Case {
        name: "no-task-empty-body",
        window: 32,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: None,
        body: 0,
        head: 10,
        windows: Some(&[(0, 0)]),
    },
    Case {
        name: "task-empty-body",
        window: 32,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: Some(3),
        body: 0,
        head: 19,
        windows: Some(&[(0, 0)]),
    },
    Case {
        name: "body-exactly-room",
        window: 32,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: Some(3),
        body: 12,
        head: 19,
        windows: Some(&[(0, 12)]),
    },
    Case {
        name: "body-room-plus-one",
        window: 32,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: Some(3),
        body: 13,
        head: 19,
        windows: Some(&[(0, 12), (9, 13)]),
    },
    Case {
        name: "task-at-task-max",
        window: 32,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: Some(4),
        body: 40,
        head: 20,
        windows: Some(&[(0, 11), (8, 19), (16, 27), (24, 35), (32, 40)]),
    },
    Case {
        name: "task-past-task-max",
        window: 32,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: Some(5),
        body: 40,
        head: 20,
        windows: Some(&[(0, 11), (8, 19), (16, 27), (24, 35), (32, 40)]),
    },
    Case {
        name: "no-task-long-body",
        window: 32,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: None,
        body: 100,
        head: 10,
        windows: Some(&[(0, 21), (18, 39), (36, 57), (54, 75), (72, 93), (90, 100)]),
    },
    Case {
        name: "overlap-zero",
        window: 32,
        overlap: 0,
        task_max: 4,
        lines: LINES,
        task: Some(2),
        body: 30,
        head: 18,
        windows: Some(&[(0, 13), (13, 26), (26, 30)]),
    },
    Case {
        name: "room-one-over-overlap",
        window: 23,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: Some(2),
        body: 9,
        head: 18,
        windows: Some(&[(0, 4), (1, 5), (2, 6), (3, 7), (4, 8), (5, 9)]),
    },
    Case {
        name: "room-equal-overlap-refused",
        window: 22,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: Some(2),
        body: 9,
        head: 18,
        windows: None,
    },
    Case {
        name: "room-none-refused",
        window: 19,
        overlap: 3,
        task_max: 4,
        lines: LINES,
        task: Some(4),
        body: 9,
        head: 20,
        windows: None,
    },
    Case {
        name: "released-profile-no-task",
        window: 2048,
        overlap: 64,
        task_max: 384,
        lines: LINES,
        task: None,
        body: 4100,
        head: 10,
        windows: Some(&[(0, 2037), (1973, 4010), (3946, 4100)]),
    },
    Case {
        name: "released-profile-task-max",
        window: 2048,
        overlap: 64,
        task_max: 384,
        lines: LINES,
        task: Some(384),
        body: 2000,
        head: 400,
        windows: Some(&[(0, 1647), (1583, 2000)]),
    },
];

/// Made-up ids `from..from + n`.
fn ids(from: u32, n: usize) -> Vec<u32> {
    (from..from + n as u32).collect()
}

struct Pieces {
    task_line: Vec<u32>,
    newline: Vec<u32>,
    content_line: Vec<u32>,
    task: Option<Vec<u32>>,
    body: Vec<u32>,
}

impl Pieces {
    fn of(case: &Case) -> Pieces {
        Pieces {
            task_line: ids(100, case.lines.0),
            newline: ids(200, case.lines.1),
            content_line: ids(300, case.lines.2),
            task: case.task.map(|n| ids(400, n)),
            body: ids(10_000, case.body),
        }
    }

    fn lines(&self) -> LineIds<'_> {
        LineIds {
            task_line: &self.task_line,
            newline: &self.newline,
            content_line: &self.content_line,
        }
    }

    /// The head as the page writes it, the task cut to `task_max`.
    fn head(&self, task_max: usize) -> Vec<u32> {
        let mut head = vec![CLS];
        if let Some(task) = &self.task {
            head.extend(&self.task_line);
            head.extend(&task[..task.len().min(task_max)]);
            head.extend(&self.newline);
        }
        head.push(SEP);
        head.extend(&self.content_line);
        head
    }
}

fn profile(case: &Case) -> TrainedProfile {
    TrainedProfile {
        window: case.window,
        overlap: case.overlap,
        task_max: case.task_max,
    }
}

#[test]
fn every_case_of_windows_f1_is_cut_as_the_page_defines() {
    for case in &CASES {
        let p = Pieces::of(case);
        let got = frame(
            profile(case),
            CLS,
            SEP,
            p.lines(),
            p.task.as_deref(),
            p.body.len(),
            TaskMode::CutAsTrained,
        );
        let Some(windows) = case.windows else {
            assert_eq!(got, Err(FramingError::Room), "{}", case.name);
            continue;
        };
        let framed = got.unwrap_or_else(|e| panic!("{}: {e:?}", case.name));
        let head = p.head(case.task_max as usize);
        assert_eq!(head.len(), case.head, "{}", case.name);
        assert_eq!(framed.head(), head.as_slice(), "{}", case.name);
        let ranges: Vec<(usize, usize)> =
            framed.ranges().iter().map(|r| (r.start, r.end)).collect();
        assert_eq!(ranges, windows, "{}", case.name);
        for (index, &(start, end)) in windows.iter().enumerate() {
            // Every window: the whole head (its content line included), the
            // body's range, then SEP; none longer than the window, and only
            // the last one shorter.
            let mut want = head.clone();
            want.extend(&p.body[start..end]);
            want.push(SEP);
            assert_eq!(
                framed.window(&p.body, SEP, index).unwrap(),
                want,
                "{} window {index}",
                case.name
            );
            assert!(want.len() <= case.window as usize, "{}", case.name);
            if index + 1 < windows.len() {
                assert_eq!(want.len(), case.window as usize, "{}", case.name);
            }
        }
        assert_eq!(framed.window(&p.body, SEP, windows.len()), None);
        let want_task = match case.task {
            None => TaskRead::None,
            Some(n) if n <= case.task_max as usize => TaskRead::Whole { ids: n },
            Some(n) => TaskRead::Cut {
                had: n,
                read: case.task_max as usize,
            },
        };
        assert_eq!(framed.task(), want_task, "{}", case.name);
    }
}

#[test]
fn the_default_refuses_a_longer_task_and_both_modes_agree_on_every_other() {
    for case in &CASES {
        let p = Pieces::of(case);
        let run = |mode| {
            frame(
                profile(case),
                CLS,
                SEP,
                p.lines(),
                p.task.as_deref(),
                p.body.len(),
                mode,
            )
        };
        match case.task {
            Some(n) if n > case.task_max as usize => {
                assert_eq!(
                    run(TaskMode::Refuse),
                    Err(FramingError::TaskTooLong {
                        len: n,
                        limit: case.task_max as usize
                    }),
                    "{}",
                    case.name
                );
                assert!(
                    matches!(
                        run(TaskMode::CutAsTrained).map(|f| f.task()),
                        Ok(TaskRead::Cut { .. })
                    ),
                    "{}",
                    case.name
                );
            }
            _ => assert_eq!(
                run(TaskMode::Refuse),
                run(TaskMode::CutAsTrained),
                "{}",
                case.name
            ),
        }
    }
    // A task of task_max + 1 ids is the task of task_max ids plus one: cut, it
    // gives exactly the windows the shorter task gives whole.
    let at_max = Pieces::of(&CASES[6]);
    let past = Pieces::of(&CASES[7]);
    let whole = frame(
        profile(&CASES[6]),
        CLS,
        SEP,
        at_max.lines(),
        at_max.task.as_deref(),
        40,
        TaskMode::Refuse,
    )
    .unwrap();
    let cut = frame(
        profile(&CASES[7]),
        CLS,
        SEP,
        past.lines(),
        past.task.as_deref(),
        40,
        TaskMode::CutAsTrained,
    )
    .unwrap();
    assert_eq!(whole.head(), cut.head());
    assert_eq!(whole.ranges(), cut.ranges());
    assert_eq!(whole.task(), TaskRead::Whole { ids: 4 });
    assert_eq!(cut.task(), TaskRead::Cut { had: 5, read: 4 });
}

#[test]
fn a_content_past_64_windows_is_framed_whole_with_no_cap() {
    // No task, window 32, overlap 3: room 21 and a stride of 18, so 1155 body
    // ids take 64 windows and 1156 take 65. Framing 1 has no window cap:
    // the version 2 runner's 64-window cap is not carried over.
    let case = &CASES[1];
    let p = Pieces::of(case);
    let at = |body: usize| {
        frame(
            profile(case),
            CLS,
            SEP,
            p.lines(),
            None,
            body,
            TaskMode::Refuse,
        )
        .unwrap()
    };
    assert_eq!(WINDOWS_MAX, 64);
    assert_eq!(at(1155).ranges().len(), 64);
    for (body, count) in [(1156, 65), (10_000, 556)] {
        let framed = at(body);
        let ranges = framed.ranges();
        assert_eq!(ranges.len(), count, "{body}");
        // Every window but the last is whole, each starts a stride after the
        // one before, and the last ends at the body's end.
        for (i, range) in ranges.iter().enumerate() {
            assert_eq!(range.start, 18 * i, "{body} window {i}");
            if i + 1 < count {
                assert_eq!(range.len(), 21, "{body} window {i}");
            }
        }
        assert_eq!(ranges.last().unwrap().end, body);
    }
}

#[test]
fn windows_needed_is_the_count_frame_cuts_at_its_edges() {
    let small = TrainedProfile {
        window: 32,
        overlap: 3,
        task_max: 4,
    };
    let released = TrainedProfile {
        window: 2048,
        overlap: 64,
        task_max: 384,
    };
    // A head of 10 (no task, lines of 5, 1 and 8): room 21, stride 18.
    for (bytes, count) in [
        (0, 1),
        (1, 1),
        (21, 1),
        (22, 2),
        (21 + 18, 2),
        (21 + 18 + 1, 3),
        (1156, 65),
    ] {
        assert_eq!(windows_needed(small, 10, bytes), Ok(count), "{bytes}");
    }
    // It is the count frame cuts for a body of that many ids, at every length
    // up to a few hundred strides.
    let case = &CASES[1];
    let p = Pieces::of(case);
    for body in 0..5_000 {
        let framed = frame(small, CLS, SEP, p.lines(), None, body, TaskMode::Refuse).unwrap();
        assert_eq!(framed.head().len(), 10);
        assert_eq!(windows_needed(small, 10, body), Ok(framed.ranges().len()));
    }
    // The released profile: a head of 10 (room 2037, stride 1973) and the
    // longest, 400 (a task of task_max ids: room 1647, stride 1583), at the
    // helper's content bound (57,344 bytes) and the tokenizer's INPUT_BYTES.
    assert_eq!(INPUT_BYTES, 262_144);
    for (head, bytes, count) in [
        (10, 2037, 1),
        (10, 2038, 2),
        (10, 57_344, 30),
        (10, INPUT_BYTES, 133),
        (400, 1647, 1),
        (400, 1648, 2),
        (400, 57_344, 37),
        (400, INPUT_BYTES, 166),
    ] {
        assert_eq!(
            windows_needed(released, head, bytes),
            Ok(count),
            "head {head}, {bytes} bytes"
        );
    }
    // A head that leaves the body more room than the overlap (27: room 4,
    // stride 1), exactly the overlap (28), or none (32, 40).
    assert_eq!(windows_needed(small, 27, 10), Ok(7));
    for head in [28, 32, 40] {
        assert_eq!(
            windows_needed(small, head, 1),
            Err(FramingError::Room),
            "{head}"
        );
    }
}

#[test]
fn every_framing_refusal_has_its_own_name() {
    let names = [
        FramingError::Room.name(),
        FramingError::TaskTooLong { len: 0, limit: 0 }.name(),
        FramingError::Resource.name(),
        FramingError::Profile.name(),
    ];
    for (i, a) in names.iter().enumerate() {
        assert!(a.starts_with("redeye-model-framing-"));
        for b in &names[i + 1..] {
            assert_ne!(a, b);
        }
    }
}
