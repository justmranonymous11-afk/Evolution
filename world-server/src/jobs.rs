//! Long background work behind a request: replays, assays and checkpoint loads.
//!
//! The server drops a handler when its client disconnects, but a blocking thread runs on. The
//! permit that limits each kind of work therefore moves into that thread and is released only when
//! the work has ended; otherwise every abandoned request would add one more running world. Queued
//! work whose requester left never starts, and running work is told to stop between two ticks.
//!
//! Where the cores are not enough, the threads that answer readers wait and not the worlds: an answer
//! may come later, but a planet does not turn more slowly because many people look at it.
use anyhow::{ensure, Result};
use sim_world::World;
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Set when nobody waits for the result any more, or when the server stops.
#[derive(Clone, Default)]
pub struct Stop {
    abandoned: Arc<AtomicBool>,
    halt: Arc<AtomicBool>,
}

impl Stop {
    pub fn on(halt: &Arc<AtomicBool>) -> Self {
        Self {
            abandoned: Arc::default(),
            halt: halt.clone(),
        }
    }

    pub fn check(&self) -> Result<()> {
        ensure!(!self.halt.load(Ordering::Acquire), "the server is stopping");
        ensure!(!self.abandoned.load(Ordering::Acquire), "the request was abandoned");
        Ok(())
    }

    /// Waits, but not longer than until it is set.
    pub fn sleep(&self, most: Duration) {
        let end = Instant::now() + most;
        while self.check().is_ok() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(100).min(most));
        }
    }
}

/// `World::advance` that can be stopped between two ticks.
pub fn advance(w: &mut World, end: u64, stop: &Stop) -> Result<()> {
    ensure!(end >= w.tick, "cannot rewind in place");
    while w.tick < end {
        stop.check()?;
        w.step().map_err(anyhow::Error::msg)?;
    }
    w.audit().map_err(anyhow::Error::msg)
}

/// Gives freed memory back to the system. A dropped world otherwise stays with the allocator, and
/// the process looks to its memory watchdog as if it still held it.
pub fn release_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Lets this thread, and nothing else of the server, stand back when others want its core. There is no
/// way back without special rights, so only threads that never step a running world may call it.
pub fn give_way() {
    // On Linux each thread has its own priority. 0 names the calling thread, the process its first one.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        const STEPS: i32 = 10;
        let worlds = libc::getpriority(libc::PRIO_PROCESS, libc::getpid() as _);
        libc::setpriority(libc::PRIO_PROCESS, 0, worlds + STEPS);
    }
}

struct SetOnDrop(Arc<AtomicBool>);
impl Drop for SetOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Requests that readers may have open for each piece of work that runs at the same time.
const QUEUE: usize = 32;

/// Lets one piece of work of its kind run at a time, or a few where `of_readers` says so.
pub struct Gate {
    turn: Arc<Semaphore>,
    /// Places for `run_soon`, held until the requester has its answer or leaves.
    queue: Semaphore,
    halt: Arc<AtomicBool>,
    /// The work makes whole worlds, so its memory is given back when it ends. That holds up every
    /// thread that asks for memory meanwhile.
    worlds: bool,
}

impl Gate {
    pub fn new(halt: &Arc<AtomicBool>) -> Self {
        Self {
            turn: Arc::new(Semaphore::new(1)),
            queue: Semaphore::new(QUEUE),
            halt: halt.clone(),
            worlds: true,
        }
    }

    /// For work that only reads what is stored, `turns` pieces of it at a time.
    pub fn of_readers(halt: &Arc<AtomicBool>, turns: usize) -> Self {
        Self {
            worlds: false,
            turn: Arc::new(Semaphore::new(turns)),
            queue: Semaphore::new(QUEUE * turns),
            ..Self::new(halt)
        }
    }

    /// Runs `f` on a blocking thread when its turn comes.
    pub async fn run<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Stop) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let permit = self.turn.clone().acquire_owned().await?;
        self.start(permit, f).await
    }

    /// Like `run`, but `None` when too many wait already: the last one would wait too long.
    pub async fn run_soon<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Stop) -> Result<T> + Send + 'static,
    ) -> Option<Result<T>> {
        let _place = self.queue.try_acquire().ok()?;
        Some(self.run(f).await)
    }

    /// Like `run`, but `None` when other work holds the turn.
    pub async fn try_run<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Stop) -> Result<T> + Send + 'static,
    ) -> Option<Result<T>> {
        let permit = self.turn.clone().try_acquire_owned().ok()?;
        Some(self.start(permit, f).await)
    }

    async fn start<T: Send + 'static>(
        &self,
        permit: OwnedSemaphorePermit,
        f: impl FnOnce(&Stop) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let stop = Stop::on(&self.halt);
        let _requester = SetOnDrop(stop.abandoned.clone());
        let worlds = self.worlds;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            stop.check()?;
            let result = f(&stop);
            if worlds {
                release_memory();
            }
            result
        })
        .await?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn a_thread_gives_way_for_itself_only() {
        let nice = || unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
        let before = nice();
        let there = std::thread::spawn(move || {
            give_way();
            // Again, as a thread does that was started by one of these.
            give_way();
            nice()
        });
        assert_eq!(there.join().unwrap(), (before + 10).min(19));
        assert_eq!(nice(), before);
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn abandoned_work_keeps_its_turn_until_it_ends() {
        let halt = Arc::<AtomicBool>::default();
        let gate = Arc::new(Gate::new(&halt));
        let (running, peak, started) = (
            Arc::<AtomicUsize>::default(),
            Arc::<AtomicUsize>::default(),
            Arc::<AtomicUsize>::default(),
        );
        // Each piece needs 50 ms to notice that it should stop, like a slow tick.
        let work = || {
            let (running, peak, started) = (running.clone(), peak.clone(), started.clone());
            move |stop: &Stop| -> Result<()> {
                started.fetch_add(1, Ordering::SeqCst);
                peak.fetch_max(running.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                let result = loop {
                    std::thread::sleep(Duration::from_millis(50));
                    if let Err(e) = stop.check() {
                        break Err(e);
                    }
                };
                running.fetch_sub(1, Ordering::SeqCst);
                result
            }
        };
        let requests: Vec<_> = (0..20)
            .map(|_| {
                let (gate, work) = (gate.clone(), work());
                tokio::spawn(async move { gate.run(work).await })
            })
            .collect();
        while started.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(gate.try_run(|_| Ok(())).await.is_none());
        for r in &requests {
            r.abort();
        }
        // The next request waits for the running piece, not for the 19 that were queued.
        gate.run(|_| Ok(())).await.unwrap();
        assert_eq!(running.load(Ordering::SeqCst), 0);
        assert_eq!(peak.load(Ordering::SeqCst), 1);
        assert!(started.load(Ordering::SeqCst) <= 2);

        // Of those that wait their turn only some are taken, and whoever leaves makes room.
        let waiting: Vec<_> = (0..QUEUE)
            .map(|_| {
                let (gate, work) = (gate.clone(), work());
                tokio::spawn(async move { gate.run_soon(work).await })
            })
            .collect();
        while gate.queue.available_permits() > 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(gate.run_soon(|_| Ok(())).await.is_none());
        for r in &waiting {
            r.abort();
        }
        for r in waiting {
            assert!(r.await.unwrap_err().is_cancelled());
        }
        gate.run_soon(|_| Ok(())).await.unwrap().unwrap();

        // A stopping server ends work whose requester still waits.
        halt.store(true, Ordering::Release);
        assert!(gate.run(work()).await.unwrap_err().to_string().contains("stopping"));
    }

    #[test]
    fn a_stoppable_advance_ends_in_the_same_state() {
        let mut a = World::new(813).unwrap();
        let mut b = a.clone();
        a.advance(70).unwrap();
        let stop = Stop::default();
        advance(&mut b, 70, &stop).unwrap();
        assert_eq!(a.hash().unwrap(), b.hash().unwrap());
        assert!(advance(&mut b, 69, &stop).is_err());
        stop.abandoned.store(true, Ordering::Release);
        assert!(advance(&mut b, 80, &stop).is_err());
        assert_eq!(b.tick, 70);
    }
}
