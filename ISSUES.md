# Issues

## `pop_dirty` reports `Redo` for an action which was never reported as `Push`

`MaskImage::pop_dirty`, implemented in `imanot/src/mask/history.rs`

An undo cancels a pending push. If the action is then redone before the next
`pop_dirty`, it is reported as `Redo`, although its `Push` was never returned:

| Step     | Pending now | Expected |
| -------- | ----------- | -------- |
| push `x` | `Push x`    | `Push x` |
| undo `x` | empty       | empty    |
| redo `x` | `Redo x`    | `Push x` |

### Impact

A secondary history kept in sync by `pop_dirty` (e.g. a circle tool storing
center and radius per action) has no entry for `x`. On `Redo` it either runs
past the end of its stack, or reuses an old entry which the push of `x` should
have overwritten, so `x` gets the metadata of another action.

It only occurs if changes pile up between two pops, e.g. if a tool only syncs
while it is active. Calling `pop_dirty` until it returns `None` in every frame
avoids it: a frame handles at most one undo or redo, before the tools push.

### Possible fix

Remember in `History` which actions were already reported:

```rust
/// Number of `actions` whose push is no longer pending
known: usize,
```

- `redo`: add `Push` instead of `Redo` if the index of the action is `>= known`
- `pop_dirty`: when returning a `Push`, set `known` to the index after it
- `mark_not_dirty`: raise `known` to `end`
- `push`: lower `known` to `end`, as the actions above are overwritten

The test `undo_and_redo_cancel_each_other` expects the current behavior and has
to expect `Push` for `b` and `b2` again.

Tried with a secondary history compared to the real one in 20,000 random runs,
syncing only now and then: 5,179 were wrong without the fix, none with it.
