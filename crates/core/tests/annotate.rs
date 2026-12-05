//! `AnnotateV1`: both sides of every bound, every refusal by name, and the
//! canonical fixed point.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::float_cmp,
    reason = "a test reports by panicking - that is what the harness is for"
)]

use redeye_core::annotate::{
    AnnotateError, Answer, Question, Request, Response, Shape, Slice, canonical_choice,
    canonical_probability,
};
use redeye_core::bounds::{
    ANNOTATE_ALTERNATIVES_MAX, ANNOTATE_INPUT_SLICES_MAX, ANNOTATE_INPUT_TOKENS_MAX,
    ANNOTATE_QUESTIONS_MAX, ANNOTATE_RESPONSE_BYTES_MAX, NORMALIZATION_TOLERANCE,
    PROBABILITY_SCALE,
};
use redeye_core::wire::ModelIdentity;

const MODEL: ModelIdentity = ModelIdentity::from_unverified_bytes([42; 32]);

fn question(id: u16, shape: Shape) -> Question {
    Question {
        id,
        shape,
        criteria: [u8::try_from(id % 200).unwrap(); 32],
    }
}

fn request(questions: Vec<Question>, slices: Vec<Slice>) -> Request {
    Request {
        action: [1; 32],
        policy: [2; 32],
        profile: ModelIdentity::from_unverified_bytes([3; 32]),
        slices,
        questions,
    }
}

fn simple() -> Request {
    request(
        vec![question(1, Shape::Choice(3)), question(2, Shape::Score)],
        vec![Slice {
            commitment: [4; 32],
            tokens: 512,
        }],
    )
}

fn third() -> u32 {
    PROBABILITY_SCALE / 3
}

fn response(request: &Request, answers: Vec<(u16, Answer)>) -> Response {
    Response {
        request: request.digest().unwrap(),
        model: MODEL,
        answers,
    }
}

fn good_answers() -> Vec<(u16, Answer)> {
    vec![
        (1, Answer::Choice(vec![third(), third(), third() + 1])),
        (2, Answer::Score(PROBABILITY_SCALE / 4)),
    ]
}

#[test]
fn a_request_and_its_response_read_back_exactly() {
    let request = simple();
    let bytes = request.encode().unwrap();
    assert_eq!(Request::decode(&bytes).unwrap(), request);
    let answer = response(&request, good_answers());
    let bytes = answer.encode().unwrap();
    assert_eq!(Response::decode(&bytes, &request, &MODEL).unwrap(), answer);
    for len in 0..bytes.len() {
        assert!(
            Response::decode(&bytes[..len], &request, &MODEL).is_err(),
            "torn at {len}"
        );
    }
    let mut tail = bytes.clone();
    tail.push(0);
    assert!(Response::decode(&tail, &request, &MODEL).is_err());
    assert_ne!(answer.digest().unwrap(), request.digest().unwrap());
}

#[test]
fn questions_and_alternatives_are_bounded_on_both_sides() {
    let many = |count: u16| {
        request(
            (0..count).map(|id| question(id, Shape::Score)).collect(),
            vec![],
        )
    };
    let max = u16::try_from(ANNOTATE_QUESTIONS_MAX).unwrap();
    assert!(many(max).encode().is_ok());
    assert_eq!(many(max + 1).encode(), Err(AnnotateError::Questions));
    assert_eq!(many(0).encode(), Err(AnnotateError::Questions));
    let alternatives = u8::try_from(ANNOTATE_ALTERNATIVES_MAX).unwrap();
    let choice = |count: u8| request(vec![question(1, Shape::Choice(count))], vec![]);
    assert!(choice(alternatives).encode().is_ok());
    assert_eq!(
        choice(alternatives + 1).encode(),
        Err(AnnotateError::Alternatives)
    );
    assert_eq!(choice(1).encode(), Err(AnnotateError::Alternatives));
    assert!(choice(2).encode().is_ok());
    let twice = request(
        vec![question(1, Shape::Score), question(1, Shape::Score)],
        vec![],
    );
    assert_eq!(twice.encode(), Err(AnnotateError::DuplicateQuestion));
}

#[test]
fn input_past_its_token_bound_is_refused_never_truncated() {
    let tokens = |each: &[u32]| {
        request(
            vec![question(1, Shape::Score)],
            each.iter()
                .map(|tokens| Slice {
                    commitment: [5; 32],
                    tokens: *tokens,
                })
                .collect(),
        )
    };
    let half = ANNOTATE_INPUT_TOKENS_MAX / 2;
    assert!(tokens(&[half, half]).encode().is_ok());
    assert_eq!(
        tokens(&[half, half + 1]).encode(),
        Err(AnnotateError::InputTooLarge)
    );
    assert_eq!(
        tokens(&[u32::MAX, 2]).encode(),
        Err(AnnotateError::InputTooLarge)
    );
    assert_eq!(
        AnnotateError::InputTooLarge.name(),
        "AnnotationInputTooLarge"
    );
    let slices = |count: usize| tokens(&vec![1; count]);
    assert!(slices(ANNOTATE_INPUT_SLICES_MAX).encode().is_ok());
    assert_eq!(
        slices(ANNOTATE_INPUT_SLICES_MAX + 1).encode(),
        Err(AnnotateError::Slices)
    );
    // The decoder holds the same rules over bytes it did not write.
    let mut bytes = tokens(&[half, half]).encode().unwrap();
    let at = 1 + 32 * 3 + 2 + 32;
    bytes[at..at + 4].copy_from_slice(&(half + 1).to_le_bytes());
    assert_eq!(Request::decode(&bytes), Err(AnnotateError::InputTooLarge));
}

#[test]
fn a_response_past_its_bound_is_refused_before_it_is_parsed() {
    let request = simple();
    let garbage = vec![0xee; ANNOTATE_RESPONSE_BYTES_MAX + 1];
    assert_eq!(
        Response::decode(&garbage, &request, &MODEL),
        Err(AnnotateError::ResponseTooLarge)
    );
}

#[test]
fn every_answer_is_held_to_its_question() {
    let request = simple();
    let refuse = |answers: Vec<(u16, Answer)>, error: AnnotateError| {
        let bytes = response(&request, answers).encode().unwrap();
        assert_eq!(Response::decode(&bytes, &request, &MODEL), Err(error));
    };
    let choice = Answer::Choice(vec![third(), third(), third() + 1]);
    let score = Answer::Score(1);
    refuse(
        vec![(1, choice.clone()), (1, choice.clone())],
        AnnotateError::DuplicateQuestion,
    );
    refuse(
        vec![(1, choice.clone()), (9, score.clone())],
        AnnotateError::UnknownQuestion,
    );
    refuse(vec![(1, choice.clone())], AnnotateError::MissingAnswer);
    refuse(
        vec![(1, score.clone()), (2, score.clone())],
        AnnotateError::Shape,
    );
    refuse(
        vec![
            (
                1,
                Answer::Choice(vec![PROBABILITY_SCALE / 2, PROBABILITY_SCALE / 2]),
            ),
            (2, score.clone()),
        ],
        AnnotateError::MissingAlternatives,
    );
    refuse(
        vec![
            (1, Answer::Choice(vec![PROBABILITY_SCALE + 1, 0, 0])),
            (2, score.clone()),
        ],
        AnnotateError::Range,
    );
    refuse(
        vec![
            (1, choice.clone()),
            (2, Answer::Score(PROBABILITY_SCALE + 1)),
        ],
        AnnotateError::Range,
    );
    let off = third() + NORMALIZATION_TOLERANCE + 2;
    refuse(
        vec![
            (1, Answer::Choice(vec![third(), third(), off])),
            (2, score.clone()),
        ],
        AnnotateError::Normalization,
    );
    let within = third() + NORMALIZATION_TOLERANCE;
    let bytes = response(
        &request,
        vec![
            (1, Answer::Choice(vec![third(), third(), within])),
            (2, score.clone()),
        ],
    )
    .encode()
    .unwrap();
    assert!(Response::decode(&bytes, &request, &MODEL).is_ok());
    // Another request's answer, and another model's.
    let mut other = simple();
    other.policy = [7; 32];
    let bytes = response(&other, good_answers()).encode().unwrap();
    assert_eq!(
        Response::decode(&bytes, &request, &MODEL),
        Err(AnnotateError::RequestMismatch)
    );
    let bytes = response(&request, good_answers()).encode().unwrap();
    assert_eq!(
        Response::decode(
            &bytes,
            &request,
            &ModelIdentity::from_unverified_bytes([43; 32])
        ),
        Err(AnnotateError::ModelMismatch)
    );
    let mut version = bytes;
    version[0] = 2;
    assert_eq!(
        Response::decode(&version, &request, &MODEL),
        Err(AnnotateError::Version)
    );
}

#[test]
fn probabilities_are_canonical_fixed_point_or_refused() {
    assert_eq!(
        canonical_probability(f64::NAN),
        Err(AnnotateError::NonFinite)
    );
    assert_eq!(
        canonical_probability(f64::INFINITY),
        Err(AnnotateError::NonFinite)
    );
    assert_eq!(
        canonical_probability(f64::NEG_INFINITY),
        Err(AnnotateError::NonFinite)
    );
    assert_eq!(canonical_probability(-0.000_001), Err(AnnotateError::Range));
    assert_eq!(canonical_probability(1.000_001), Err(AnnotateError::Range));
    assert_eq!(canonical_probability(0.0), Ok(0));
    assert_eq!(canonical_probability(1.0), Ok(PROBABILITY_SCALE));
    assert_eq!(canonical_probability(0.5), Ok(PROBABILITY_SCALE / 2));
    assert_eq!(canonical_probability(0.123_456_5), Ok(123_457));
    assert_eq!(
        canonical_choice(&[0.2, 0.3, 0.5]),
        Ok(vec![200_000, 300_000, 500_000])
    );
    assert_eq!(
        canonical_choice(&[0.2, 0.3, 0.4]),
        Err(AnnotateError::Normalization)
    );
    assert_eq!(canonical_choice(&[1.0]), Err(AnnotateError::Alternatives));
    assert_eq!(
        canonical_choice(&[0.5, f64::NAN]),
        Err(AnnotateError::NonFinite)
    );
    let many = vec![1.0 / 17.0; ANNOTATE_ALTERNATIVES_MAX + 1];
    assert_eq!(canonical_choice(&many), Err(AnnotateError::Alternatives));
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

/// `AnnotateV1`'s request and response, byte for byte, and the request's
/// digest. The bytes are fixed; the digests are taken in the
/// `"REDEYE-CONTENT-V1"` frame.
#[test]
fn annotate_v1_request_and_response_bytes_are_frozen() {
    let request = Request {
        action: [0xB1; 32],
        policy: [0xB2; 32],
        profile: ModelIdentity::from_unverified_bytes([0xB3; 32]),
        slices: vec![Slice {
            commitment: [0xB4; 32],
            tokens: 0x0304,
        }],
        questions: vec![
            Question {
                id: 0x0506,
                shape: Shape::Choice(3),
                criteria: [0xB5; 32],
            },
            Question {
                id: 7,
                shape: Shape::Score,
                criteria: [0xB6; 32],
            },
        ],
    };
    let expected: Vec<u8> = [
        &[1u8][..],    // the protocol's version
        &[0xB1; 32],   // action
        &[0xB2; 32],   // policy
        &[0xB3; 32],   // profile: the model asked
        &[1, 0],       // one slice
        &[0xB4; 32],   // its commitment
        &[4, 3, 0, 0], // its tokens
        &[2, 0],       // two questions
        &[6, 5, 1, 3], // id 0x0506, a choice of three
        &[0xB5; 32],   // its criteria
        &[7, 0, 2, 0], // id 7, a score
        &[0xB6; 32],   // its criteria
    ]
    .concat();
    assert_eq!(expected.len(), 209);
    assert_eq!(request.encode().unwrap(), expected);
    assert_eq!(Request::decode(&expected).unwrap(), request);
    let digest = request.digest().unwrap();
    assert_eq!(hex(&digest), REQUEST_DIGEST);

    let model = ModelIdentity::from_unverified_bytes([0xB7; 32]);
    let response = Response {
        request: digest,
        model,
        answers: vec![
            (0x0506, Answer::Choice(vec![500_000, 300_000, 200_000])),
            (7, Answer::Score(250_000)),
        ],
    };
    let expected: Vec<u8> = [
        &[1u8][..],       // the protocol's version
        &digest[..],      // the request answered
        &[0xB7; 32],      // model: the model that answered
        &[2, 0],          // two answers
        &[6, 5, 1, 3, 0], // id 0x0506, a choice, three probabilities
        &500_000u32.to_le_bytes(),
        &300_000u32.to_le_bytes(),
        &200_000u32.to_le_bytes(),
        &[7, 0, 2], // id 7, a score
        &250_000u32.to_le_bytes(),
    ]
    .concat();
    assert_eq!(expected.len(), 91);
    assert_eq!(response.encode().unwrap(), expected);
    assert_eq!(
        Response::decode(&expected, &request, &model).unwrap(),
        response
    );
    assert_eq!(hex(&response.digest().unwrap()), RESPONSE_DIGEST);
}

const REQUEST_DIGEST: &str = "a667e0cd81fc368fee084fc6bc1f890093d57a67f03ca90cb116f3e0b83d6a85";
const RESPONSE_DIGEST: &str = "319600a6e251db0707897c55de3fdf698ab47846ccb1dd765326b400d13d5151";
