//! A job in a thread of its own, run whenever requested but never twice at
//! once: e.g. encoding the displayed image for SAM, which takes a while while
//! the display may change every frame (dragging a limit).

use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicBool, Ordering},
    mpsc::{SyncSender, sync_channel},
};

/// Runs a job in a thread of its own on [`Debounced::request`]. Requests while
/// it runs are only stored: once it's done, it runs once more right away, for
/// all of them. The latest result is kept.
///
/// Dropping it ends the thread once the running job is done.
pub(super) struct Debounced<T> {
    /// Holds at most one request: those while it's pending are merged into it
    requests: SyncSender<()>,
    shared: Arc<Shared<T>>,
}

struct Shared<T> {
    /// Of the job that ran last
    latest: Mutex<Option<T>>,
    /// The [`Debounced`] is gone: a pending request isn't run anymore
    closed: AtomicBool,
}

impl<T: Send + 'static> Debounced<T> {
    /// The thread running `job`, which waits for the first request. A job
    /// returning `None` leaves no result. `ctx` is repainted after each job,
    /// once its result is kept, to use it.
    pub(super) fn start(
        name: &str,
        ctx: egui::Context,
        mut job: impl FnMut() -> Option<T> + Send + 'static,
    ) -> Self {
        let (requests, received) = sync_channel(1);
        let shared = Arc::new(Shared {
            latest: Mutex::new(None),
            closed: AtomicBool::new(false),
        });
        let worker = shared.clone();
        let spawned = std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                // Ends once the `Debounced` is dropped
                for () in received {
                    if worker.closed.load(Ordering::Relaxed) {
                        return;
                    }
                    let result = job();
                    *worker.latest.lock().unwrap_or_else(PoisonError::into_inner) = result;
                    // After the result is kept, for the frame to find it
                    ctx.request_repaint();
                }
            });
        if let Err(e) = spawned {
            log::error!("{name} can't run: {e}");
        }
        Self { requests, shared }
    }

    /// Runs the job: right away, or once the running one is done. Further
    /// requests until it starts are merged into this one.
    pub(super) fn request(&self) {
        // Full: already requested
        let _ = self.requests.try_send(());
    }

    /// Calls `f` with the result of the job that ran last, if it left one
    pub(super) fn latest<R>(&self, f: impl FnOnce(&T) -> R) -> Option<R> {
        let latest = self.shared.latest.lock();
        latest
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(f)
    }
}

impl<T> Drop for Debounced<T> {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};

    use super::*;

    const WAIT: Duration = Duration::from_secs(5);

    /// A context telling `repaints` about each repaint requested
    fn repainted() -> (egui::Context, mpsc::Receiver<()>) {
        let ctx = egui::Context::default();
        let (repaint, repaints) = mpsc::channel();
        ctx.set_request_repaint_callback(move |_| {
            let _ = repaint.send(());
        });
        (ctx, repaints)
    }

    /// Runs frames until egui asks for no more, as the app would after a
    /// repaint: later requests are reported again. Leaves no repaint reported.
    fn run_frames(ctx: &egui::Context, repaints: &mpsc::Receiver<()>) {
        loop {
            ctx.run_ui(egui::RawInput::default(), |_| {})
                .drop_without_applying_deltas();
            if !ctx.has_requested_repaint() {
                break;
            }
        }
        while repaints.try_recv().is_ok() {}
    }

    #[test]
    fn requests_while_running_run_the_job_once_more_right_after() {
        let (started, starts) = mpsc::channel();
        let (finish, finishes) = mpsc::channel::<()>();
        let (ctx, repaints) = repainted();
        let mut runs = 0;
        let debounced = Debounced::start("test", ctx.clone(), move || {
            runs += 1;
            started.send(runs).expect("The test waits");
            finishes.recv().expect("The test finishes the job");
            Some(runs)
        });

        debounced.request();
        assert_eq!(starts.recv_timeout(WAIT), Ok(1));
        // While the first runs, e.g. a limit being dragged
        for _ in 0..5 {
            debounced.request();
        }
        assert!(starts.try_recv().is_err(), "Not twice at once");
        finish.send(()).expect("Running");
        assert_eq!(repaints.recv_timeout(WAIT), Ok(()), "Repainted");
        assert_eq!(
            starts.recv_timeout(WAIT),
            Ok(2),
            "Right after, once for all of them"
        );
        assert_eq!(debounced.latest(|&runs| runs), Some(1), "Kept before");
        // The frame of the repaint
        run_frames(&ctx, &repaints);
        finish.send(()).expect("Running");
        assert_eq!(repaints.recv_timeout(WAIT), Ok(()), "Repainted");
        assert_eq!(debounced.latest(|&runs| runs), Some(2), "Kept before");
        assert!(
            starts.recv_timeout(Duration::from_millis(100)).is_err(),
            "No further run without requests"
        );
    }

    #[test]
    fn the_thread_ends_with_the_drop() {
        let (ended, ends) = mpsc::channel::<()>();
        let debounced = Debounced::start("test", egui::Context::default(), move || {
            let _keep = &ended;
            Some(())
        });
        drop(debounced);
        // The job (owning the sender) is dropped with the thread
        assert_eq!(
            ends.recv_timeout(WAIT),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }
}
