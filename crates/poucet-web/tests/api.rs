//! The JavaScript API on the fixture, in WebAssembly under Node
//! (`cargo test --target wasm32-unknown-unknown -p poucet-web`).
#![cfg(target_arch = "wasm32")]

use js_sys::{Array, Function, Object, Reflect};
use poucet_engine::fixture::{build_gguf, build_habit, FixtureSpec, Words};
use poucet_web::Poucet;
use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test as test;

fn get(o: &JsValue, k: &str) -> JsValue {
    Reflect::get(o, &JsValue::from_str(k)).unwrap()
}

fn opts(pairs: &[(&str, JsValue)]) -> JsValue {
    let o = Object::new();
    for (k, v) in pairs {
        Reflect::set(&o, &JsValue::from_str(k), v).unwrap();
    }
    o.into()
}

#[test]
fn the_api_round_trips_a_day() {
    let spec = FixtureSpec::test();
    let base = build_gguf(&spec);
    let mut p = Poucet::load(&base, None).unwrap();
    p.set_clock(1_780_000_000.0);
    let info: JsValue = p.info().into();
    assert_eq!(get(&info, "vocabSize").as_f64(), Some(512.0));

    let mut w = Words::new(5);
    let fact = w.sentence(7);
    let ids = p.tokenize(&fact);
    // decoding keeps the line prefix space of Amendment 3
    assert_eq!(p.detokenize(&ids), format!(" {fact}"));

    let id = p.teach("", &fact, "user").unwrap();
    assert_eq!(id, 1);
    let text = format!("{} {}\n{}\n", w.sentence(5), w.sentence(4), fact);
    let events = p
        .feed(
            &text,
            opts(&[("origin", "world".into()), ("learn", true.into())]),
        )
        .unwrap();
    assert!(events.length() >= 3);
    let first = events.get(0);
    assert!(get(&first, "surprise").as_f64().unwrap() > 0.0);
    assert!(Array::is_array(&get(&first, "credited")));

    // generation with a callback that stops after 3 tokens (the prompt is one after which the
    // random fixture does not emit EOS within 3 tokens; a fixture change may require another)
    let cb = Function::new_with_args(
        "t",
        "globalThis.__n = (globalThis.__n || 0) + 1; return globalThis.__n < 3;",
    );
    let rep: JsValue = p
        .generate(
            &fact[..12],
            opts(&[
                ("maxTokens", 10.into()),
                ("temperature", 0.into()),
                ("memory", true.into()),
            ]),
            &cb,
        )
        .unwrap()
        .into();
    assert_eq!(get(&rep, "tokens").as_f64(), Some(3.0));
    assert_eq!(
        get(&rep, "stopped").as_string().as_deref(),
        Some("callback")
    );

    let pebbles = p.pebbles(JsValue::UNDEFINED).unwrap();
    assert!(pebbles.length() >= 1);
    p.pin(1, true).unwrap();
    let snap = p.snapshot();
    let hash = p.state_hash();
    let mut q = Poucet::load(&base, None).unwrap();
    let r: JsValue = q.restore(&snap).unwrap().into();
    assert_eq!(get(&r, "baseMatch").as_bool(), Some(true));
    assert_eq!(q.state_hash(), hash);
    assert_eq!(q.export_day(), snap);

    let habit = build_habit(
        &spec,
        &poucet_engine::hash::hex(&poucet_engine::hash::sha256(&base)),
        2,
        4,
        &[1],
        &[],
    );
    let hr: JsValue = q.apply_habit(&habit).unwrap().into();
    assert_eq!(get(&hr, "night").as_f64(), Some(2.0));
    q.forget(1).unwrap();
    assert!(q.forget(1).is_err());
    assert!(p.feed("x", opts(&[("origin", "nobody".into())])).is_err());
}
