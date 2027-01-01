//! AIが書いた taiko の単語 → ノーツ。

use super::tokens::Event;
use crate::osufile::{HitObject, TimingPoint};

pub fn notes(_events: &[Event], _reds: &[TimingPoint]) -> Vec<HitObject> {
    vec![]
}
