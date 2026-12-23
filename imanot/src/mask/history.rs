//! History is a stack of actions that can be aplied to Vec<SubGroups>.
//! There is no undo on Vec<SubGroups>, but the original Vec<SubGroup> can be converted multiple times to get the Aggregated result.
//! This way, a we don't need to implement undo, which would require additional infos in HistoryAction
use std::collections::VecDeque;

use imask::{ImaskSet, SortedRanges};

use crate::{AffectedLayer, PixelArea};

use super::pixel_area_stack::Layer;

fn take_layer_ranges(
    layers: &mut Vec<Layer>,
    idx: usize,
) -> (&mut Layer, Option<SortedRanges<u32>>) {
    let target = super::prepare_layer_space(layers, idx);
    let ranges = target.clear_ranges();
    (target, ranges)
}

fn apply_add(layers: &mut Vec<Layer>, idx: usize, add: &HistoryActionAdd) {
    let (target, maybe_existing) = take_layer_ranges(layers, idx);
    if let Some(existing) = maybe_existing {
        let new_spans = add.pixel_area.spans::<u64>();
        let mapped = existing.map_span_inplace(|existing_spans| existing_spans.union(new_spans));
        if let Some(new_area) = mapped {
            target.set_ranges(new_area);
        }
    } else {
        target.set_ranges(add.pixel_area.clone());
    };
}
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct HistoryActionAdd {
    pub pixel_area: SortedRanges<u32>,
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct HistoryActionClear {
    pub ranges: SortedRanges<u32>,
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct HistoryActionReplace {
    pub pixel_area: SortedRanges<u32>,
}

fn apply_replace(
    layers: &mut Vec<Layer>,
    idxs: impl IntoIterator<Item = usize>,
    replace: &HistoryActionReplace,
) {
    let source = replace.pixel_area.clone();
    let mut idxs = idxs.into_iter();
    let Some(first) = idxs.next() else {
        return;
    };
    idxs.for_each(|idx| {
        super::prepare_layer_space(layers, idx).set_ranges(source.clone());
    });
    super::prepare_layer_space(layers, first).set_ranges(source);
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub enum HistoryActionKind {
    Add(HistoryActionAdd),
    Reset,
    Clear(HistoryActionClear),
    Replace(HistoryActionReplace),
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct HistoryAction {
    pub kind: HistoryActionKind,
    pub layer: AffectedLayer,
    pub tracked: bool,
}

impl HistoryAction {
    pub fn layer(&self) -> AffectedLayer {
        self.layer
    }
    pub(in crate::mask) fn apply(&self, mut rest: Vec<Layer>) -> Vec<Layer> {
        match &self.kind {
            HistoryActionKind::Add(add) => match self.layer {
                AffectedLayer::Unspecified => {
                    let color = crate::random_color_from_seed(rest.len() as u16);
                    let pixel_area = PixelArea::from_ranges(add.pixel_area.clone(), color);
                    rest.push(Layer::Filled(pixel_area));
                    rest
                }
                AffectedLayer::Layer(idx) => {
                    apply_add(&mut rest, idx, add);
                    rest
                }
                AffectedLayer::Range(start, Some(end)) => {
                    for idx in start..end {
                        apply_add(&mut rest, idx, add);
                    }
                    rest
                }
                AffectedLayer::Range(start, None) => {
                    for idx in start..rest.len() {
                        apply_add(&mut rest, idx, add);
                    }
                    rest
                }
            },
            HistoryActionKind::Reset => match self.layer {
                AffectedLayer::Unspecified => {
                    rest.clear();
                    rest
                }
                affected => {
                    for (idx, target) in rest.iter_mut().enumerate() {
                        if affected.affects(idx) {
                            target.clear_ranges();
                        }
                    }
                    rest
                }
            },
            HistoryActionKind::Clear(clear) => {
                for (idx, target) in rest.iter_mut().enumerate() {
                    if self.layer.affects(idx)
                        && let Some(ranges) = target.clear_ranges()
                        && let Some(new_area) = ranges.map_span_inplace(|existing_spans| {
                            existing_spans.subtract(clear.ranges.spans::<u64>())
                        })
                    {
                        target.set_ranges(new_area);
                    }
                }
                rest
            }
            HistoryActionKind::Replace(replace) => match self.layer {
                AffectedLayer::Unspecified => {
                    let idxs = 0..rest.len();
                    apply_replace(&mut rest, idxs, replace);
                    rest
                }
                AffectedLayer::Layer(idx) => {
                    apply_replace(&mut rest, std::iter::once(idx), replace);
                    rest
                }
                AffectedLayer::Range(start, Some(end)) => {
                    apply_replace(&mut rest, start..end, replace);
                    rest
                }
                AffectedLayer::Range(start, None) => {
                    let idxs = start..rest.len();
                    apply_replace(&mut rest, idxs, replace);
                    rest
                }
            },
        }
    }
}

/// Why the masks changed, see [`DirtyAction`]
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum DirtyReason {
    Push,
    Undo,
    Redo,
}

/// A change of the masks, see [`MaskImage::pop_dirty`](crate::MaskImage::pop_dirty)
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct DirtyAction<'a> {
    pub layer: AffectedLayer,
    pub reason: DirtyReason,
    /// What was pushed, undone or redone
    pub action: &'a HistoryActionKind,
}

#[derive(Default)]
pub struct History {
    actions: Vec<HistoryAction>,
    end: usize,
    /// Pending changes in the order they occurred. An undo is never behind a
    /// push or redo, as it cancels that one instead of being added.
    dirty: VecDeque<DirtyReason>,
    /// Actions overwritten by a push while their undo was pending
    removed: Vec<HistoryAction>,
    /// The last one popped from `removed`, for the caller to borrow
    popped: Option<HistoryAction>,
}

impl History {
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &'_ HistoryAction> {
        self.actions.iter().take(self.end)
    }

    pub(crate) fn random_seed(&self) -> u16 {
        self.end as u16
    }

    pub fn is_dirty(&self) -> bool {
        !self.dirty.is_empty()
    }

    pub fn take_dirty(&mut self) -> Option<AffectedLayer> {
        let mut last = None;
        while let Some(dirty) = self.pop_dirty() {
            last = Some(dirty.layer);
        }
        last
    }

    /// See [`MaskImage::pop_dirty`](crate::MaskImage::pop_dirty)
    pub fn pop_dirty(&mut self) -> Option<DirtyAction<'_>> {
        let reason = self.dirty.pop_front()?;
        let remaining = self.dirty.len();
        let action = if let Some(removed) = self.removed.pop() {
            self.popped.insert(removed)
        } else if reason == DirtyReason::Undo {
            &self.actions[self.end + remaining]
        } else {
            &self.actions[self.end - 1 - remaining]
        };
        Some(DirtyAction {
            layer: action.layer,
            reason,
            action: &action.kind,
        })
    }

    pub fn mark_not_dirty(&mut self) {
        self.dirty.clear();
        self.removed.clear();
    }

    /// Number of pending undos whose action can still be redone
    fn pending_undos(&self) -> usize {
        match self.dirty.back() {
            Some(DirtyReason::Undo) => self.dirty.len() - self.removed.len(),
            _ => 0,
        }
    }

    pub fn push(&mut self, new_action: HistoryAction) {
        let last_action = self.end.checked_sub(1).and_then(|i| self.actions.get(i));
        if let Some(i) = last_action
            && i.kind == HistoryActionKind::Reset
            && i.kind == new_action.kind
            && i.layer == new_action.layer
        {
            return;
        }

        let undone = self.end..self.end + self.pending_undos();
        self.removed.splice(0..0, self.actions.drain(undone));
        self.dirty.push_back(DirtyReason::Push);

        self.actions.truncate(self.end);
        self.actions.push(new_action);
        self.end = self.actions.len();
    }

    pub fn redo(&mut self) -> Option<&HistoryAction> {
        let tracked_idx = (self.end..self.actions.len()).find(|&i| self.actions[i].tracked)?;
        let mut new_end = tracked_idx + 1;
        while new_end < self.actions.len() && !self.actions[new_end].tracked {
            new_end += 1;
        }
        for _ in self.end..new_end {
            if self.pending_undos() > 0 {
                self.dirty.pop_back();
            } else {
                self.dirty.push_back(DirtyReason::Redo);
            }
        }
        self.end = new_end;
        Some(&self.actions[tracked_idx])
    }
    pub fn undo(&mut self) -> Option<&HistoryAction> {
        let tracked_idx = (0..self.end).rev().find(|&i| self.actions[i].tracked)?;
        for _ in tracked_idx..self.end {
            if let Some(DirtyReason::Push | DirtyReason::Redo) = self.dirty.back() {
                self.dirty.pop_back();
            } else {
                self.dirty.push_back(DirtyReason::Undo);
            }
        }
        self.end = tracked_idx;
        Some(&self.actions[tracked_idx])
    }
}

#[cfg(test)]
mod tests {
    use imask::Span;

    use super::*;
    use crate::PixelAreaStack;

    fn tracked_add(x: u16) -> HistoryAction {
        HistoryAction {
            kind: HistoryActionKind::Add(HistoryActionAdd {
                pixel_area: Span::new(x..x + 1, 0).into(),
            }),
            layer: AffectedLayer::Unspecified,
            tracked: true,
        }
    }

    fn untracked_add(x: u16) -> HistoryAction {
        HistoryAction {
            kind: HistoryActionKind::Add(HistoryActionAdd {
                pixel_area: Span::new(x..x + 1, 0).into(),
            }),
            layer: AffectedLayer::Unspecified,
            tracked: false,
        }
    }

    #[test]
    fn undo_empty_returns_none() {
        let mut history = History::default();
        assert_eq!(None, history.undo());
    }

    #[test]
    fn insert_undo_and_redo() {
        let mut history = History::default();
        let item = tracked_add(0);
        history.push(item.clone());
        assert_eq!(history.undo(), Some(&item));
        assert_eq!(history.undo(), None);
        assert_eq!(history.redo(), Some(&item));
    }

    #[test]
    fn push_after_undo() {
        let mut history = History::default();
        let item = tracked_add(0);
        let item2 = tracked_add(10);
        history.push(item.clone());
        assert_eq!(history.undo(), Some(&item));
        assert_eq!(history.undo(), None);
        history.push(item2);
        assert_eq!(None, history.redo());
    }

    #[test]
    fn undo_redo_group_tracked_and_untracked() {
        let mut history = History::default();
        let tracked = tracked_add(0);
        let untracked = untracked_add(10);

        history.push(tracked.clone());
        history.push(untracked.clone());

        assert_eq!(history.end, 2);

        history.undo();
        assert_eq!(history.end, 0);

        history.redo();
        assert_eq!(history.end, 2);
    }

    #[test]
    fn undo_redo_multiple_groups() {
        let mut history = History::default();
        let a = tracked_add(0);
        let b = untracked_add(10);
        let c = tracked_add(20);
        let d = untracked_add(30);

        history.push(a.clone());
        history.push(b.clone());
        history.push(c.clone());
        history.push(d.clone());
        assert_eq!(history.end, 4);

        history.undo();
        assert_eq!(history.end, 2);

        history.undo();
        assert_eq!(history.end, 0);

        history.redo();
        assert_eq!(history.end, 2);

        history.redo();
        assert_eq!(history.end, 4);
    }

    #[test]
    fn redo_stops_at_next_tracked() {
        let mut history = History::default();
        let a = tracked_add(0);
        let b = untracked_add(10);

        history.push(a.clone());
        history.push(b.clone());

        history.undo();
        assert_eq!(history.end, 0);

        history.redo();
        assert_eq!(history.end, 2);

        history.undo();
        assert_eq!(history.end, 0);
    }

    #[test]
    fn only_untracked_actions_cannot_undo() {
        let mut history = History::default();
        history.push(untracked_add(0));
        history.push(untracked_add(10));

        assert_eq!(history.end, 2);

        assert_eq!(None, history.undo());
        assert_eq!(history.end, 2);
    }

    #[test]
    fn consecutive_resets_different_layers_are_not_deduped() {
        let mut history = History::default();
        history.push(HistoryAction {
            kind: HistoryActionKind::Reset,
            layer: AffectedLayer::Layer(0),
            tracked: false,
        });
        history.push(HistoryAction {
            kind: HistoryActionKind::Reset,
            layer: AffectedLayer::Layer(1),
            tracked: false,
        });

        assert_eq!(history.actions.len(), 2);
    }

    #[test]
    fn undo_affected_layer() {
        let mut history = History::default();
        history.push(HistoryAction {
            kind: HistoryActionKind::Add(HistoryActionAdd {
                pixel_area: Span::new(0..1, 0).into(),
            }),
            layer: AffectedLayer::Layer(0),
            tracked: true,
        });
        history.push(HistoryAction {
            kind: HistoryActionKind::Add(HistoryActionAdd {
                pixel_area: Span::new(1..2, 0).into(),
            }),
            layer: AffectedLayer::Layer(1),
            tracked: true,
        });

        assert_eq!(history.take_dirty(), Some(AffectedLayer::Layer(1)));
        history.undo();
        assert_eq!(history.take_dirty(), Some(AffectedLayer::Layer(1)));
    }

    fn on_layer(action: HistoryAction, layer: usize) -> HistoryAction {
        HistoryAction {
            layer: AffectedLayer::Layer(layer),
            ..action
        }
    }

    fn dirty(action: &HistoryAction, reason: DirtyReason) -> DirtyAction<'_> {
        DirtyAction {
            layer: action.layer,
            reason,
            action: &action.kind,
        }
    }

    /// Pops everything, which must be exactly `expected`
    #[track_caller]
    fn assert_pops(history: &mut History, expected: &[DirtyAction<'_>]) {
        for dirty in expected {
            assert_eq!(history.pop_dirty().as_ref(), Some(dirty));
        }
        assert_eq!(history.pop_dirty(), None);
        assert!(!history.is_dirty());
        assert!(history.removed.is_empty());
    }

    #[test]
    fn pop_dirty_returns_every_change_in_order() {
        use DirtyReason::{Push, Redo, Undo};

        let [a, b, c] = [0, 1, 2].map(|i| on_layer(tracked_add(i), i.into()));
        let mut history = History::default();
        assert_pops(&mut history, &[]);

        history.push(a.clone());
        history.push(b.clone());
        assert_pops(&mut history, &[dirty(&a, Push), dirty(&b, Push)]);

        history.undo();
        history.undo();
        assert_eq!(history.undo(), None, "Nothing to undo");
        assert_pops(&mut history, &[dirty(&b, Undo), dirty(&a, Undo)]);

        history.redo();
        history.redo();
        assert_eq!(history.redo(), None, "Nothing to redo");
        assert_pops(&mut history, &[dirty(&a, Redo), dirty(&b, Redo)]);

        history.undo();
        // Overwrites `b`, its undo is still returned with all details
        history.push(c.clone());
        assert_pops(&mut history, &[dirty(&b, Undo), dirty(&c, Push)]);
    }

    #[test]
    fn pop_dirty_returns_actions_overwritten_by_several_pushes() {
        use DirtyReason::{Push, Undo};

        let [a, b, c, d] = [0, 1, 2, 3].map(|i| on_layer(tracked_add(i), i.into()));
        let mut history = History::default();
        history.push(a.clone());
        history.push(b.clone());
        history.mark_not_dirty();

        history.undo();
        history.push(c); // Overwrites `b`
        history.undo();
        history.undo();
        history.push(d.clone()); // Overwrites `a` and `c`, which was never popped
        assert_eq!(history.iter().collect::<Vec<_>>(), [&d]);
        assert_pops(
            &mut history,
            &[dirty(&b, Undo), dirty(&a, Undo), dirty(&d, Push)],
        );
    }

    /// E.g. dragging a selection over several layers
    #[test]
    fn pop_dirty_returns_all_actions_of_a_group() {
        use DirtyReason::{Redo, Undo};

        let a = on_layer(tracked_add(0), 0);
        let b = on_layer(untracked_add(1), 1);
        let c = on_layer(untracked_add(2), 2);
        let mut history = History::default();
        history.push(a.clone());
        history.push(b.clone());
        history.push(c.clone());
        history.mark_not_dirty();

        history.undo();
        assert_pops(
            &mut history,
            &[dirty(&c, Undo), dirty(&b, Undo), dirty(&a, Undo)],
        );
        history.redo();
        assert_pops(
            &mut history,
            &[dirty(&a, Redo), dirty(&b, Redo), dirty(&c, Redo)],
        );
    }

    #[test]
    fn dirty_until_everything_is_popped() {
        use DirtyReason::{Push, Undo};

        let [a, b] = [0, 1].map(|i| on_layer(tracked_add(i), i.into()));
        let mut history = History::default();
        history.push(a.clone());
        history.push(b);

        assert_eq!(history.pop_dirty(), Some(dirty(&a, Push)));
        assert!(history.is_dirty());

        // Back where it was before `a`, but that one was already popped
        history.undo();
        history.undo();
        assert!(history.is_dirty());
        assert_pops(&mut history, &[dirty(&a, Undo)]);
    }

    #[test]
    fn undo_and_redo_cancel_each_other() {
        use DirtyReason::{Push, Redo, Undo};

        let a = on_layer(tracked_add(0), 0);
        let b = on_layer(tracked_add(1), 1);
        let b2 = on_layer(untracked_add(2), 2);
        let mut history = History::default();
        history.push(a.clone());
        history.push(b.clone());
        history.push(b2.clone());

        // The redo is what applied them in the end
        history.undo();
        history.redo();
        assert_pops(
            &mut history,
            &[dirty(&a, Push), dirty(&b, Redo), dirty(&b2, Redo)],
        );

        history.undo();
        history.undo();
        history.redo();
        assert_pops(&mut history, &[dirty(&b2, Undo), dirty(&b, Undo)]);

        history.redo();
        history.undo();
        assert!(!history.is_dirty());
        assert_pops(&mut history, &[]);

        history.push(tracked_add(3));
        history.undo();
        assert!(!history.is_dirty());
        assert_pops(&mut history, &[]);
    }

    #[test]
    fn not_dirty_once_the_rest_is_cancelled() {
        use DirtyReason::{Redo, Undo};

        let [a, b] = [0, 1].map(|i| on_layer(tracked_add(i), i.into()));
        let mut history = History::default();
        history.push(a);
        history.push(b.clone());
        history.mark_not_dirty();

        history.undo();
        history.undo();
        assert_eq!(history.pop_dirty(), Some(dirty(&b, Undo)));
        assert!(history.is_dirty());
        history.redo();
        assert!(!history.is_dirty());
        assert_pops(&mut history, &[]);

        // The undo was already popped, so its redo is no longer hidden
        history.redo();
        assert_pops(&mut history, &[dirty(&b, Redo)]);
    }

    #[test]
    fn changes_are_forgotten_once_not_dirty() {
        let mut history = History::default();
        history.push(tracked_add(0));
        history.mark_not_dirty();
        assert_pops(&mut history, &[]);

        history.push(tracked_add(1));
        assert_eq!(history.take_dirty(), Some(AffectedLayer::Unspecified));
        assert_pops(&mut history, &[]);
    }

    #[test]
    fn dropped_reset_is_no_change() {
        let reset = HistoryAction {
            kind: HistoryActionKind::Reset,
            layer: AffectedLayer::Layer(0),
            tracked: true,
        };
        let add = on_layer(tracked_add(0), 1);
        let mut history = History::default();
        history.push(reset.clone());
        history.push(add.clone());
        history.mark_not_dirty();

        history.undo();
        history.push(reset);
        assert_pops(&mut history, &[dirty(&add, DirtyReason::Undo)]);
    }

    fn untracked_add_area(x: u16, y: u16) -> HistoryAction {
        HistoryAction {
            kind: HistoryActionKind::Add(HistoryActionAdd {
                pixel_area: Span::new(x..x + 2, y).into(),
            }),
            layer: AffectedLayer::Unspecified,
            tracked: false,
        }
    }

    fn replace_action(pixel_area: SortedRanges<u32>, layer: AffectedLayer) -> HistoryAction {
        HistoryAction {
            kind: HistoryActionKind::Replace(HistoryActionReplace { pixel_area }),
            layer,
            tracked: true,
        }
    }

    fn applied_spans(history: &History) -> Vec<(usize, Vec<Span<u32>>)> {
        PixelAreaStack::from_layer_vec(
            history
                .iter()
                .fold(Vec::new(), |acc: Vec<Layer>, r| r.apply(acc)),
        )
        .iter()
        .map(|(i, area)| (i, area.pixels.spans::<u32>().collect()))
        .collect()
    }

    #[test]
    fn replace_specific_layer() {
        let mut history = History::default();
        history.push(untracked_add_area(0, 0));
        history.push(untracked_add_area(0, 1));
        history.push(replace_action(
            Span::new(4..6, 3).into(),
            AffectedLayer::Layer(1),
        ));

        assert_eq!(
            applied_spans(&history),
            vec![(0, vec![Span::new(0..2, 0)]), (1, vec![Span::new(4..6, 3)]),]
        );
    }

    #[test]
    fn replace_unspecified_replaces_all_existing_layers() {
        let mut history = History::default();
        history.push(untracked_add_area(0, 0));
        history.push(untracked_add_area(0, 1));
        history.push(replace_action(
            Span::new(4..6, 3).into(),
            AffectedLayer::Unspecified,
        ));

        assert_eq!(
            applied_spans(&history),
            vec![(0, vec![Span::new(4..6, 3)]), (1, vec![Span::new(4..6, 3)]),]
        );
    }

    #[test]
    fn replace_range_of_layers() {
        let mut history = History::default();
        history.push(untracked_add_area(0, 0));
        history.push(untracked_add_area(0, 1));
        history.push(untracked_add_area(0, 2));
        history.push(replace_action(
            Span::new(4..6, 3).into(),
            AffectedLayer::Range(1, Some(3)),
        ));

        assert_eq!(
            applied_spans(&history),
            vec![
                (0, vec![Span::new(0..2, 0)]),
                (1, vec![Span::new(4..6, 3)]),
                (2, vec![Span::new(4..6, 3)]),
            ]
        );
    }
}
