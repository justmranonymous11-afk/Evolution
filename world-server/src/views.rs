//! Immutable reader views of committed worlds, plus the bounded listings built from them.
//!
//! Why copies and not a fair lock between ticks: single ticks of a mature world take from tens of
//! milliseconds to seconds, so a reader that waits for the running tick has an unbounded tail, and
//! every reader that holds the lock delays the simulation. The simulation thread therefore owns
//! its worlds outright and publishes copies; a reader only clones an `Arc` and never waits for a
//! tick. The price is copy time, so copies are rationed to a fixed share of the run time: a reader
//! may see a state that is a few ticks old, but it is always a complete, committed one.
use crate::history::PhylogenyRow;
use rayon::prelude::*;
use serde::Serialize;
use sim_life::LifeMetrics;
use sim_world::World;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock, RwLock,
    },
    time::{Duration, Instant},
};

pub const CELLS: usize = sim_geo::mesh::CELLS;
/// Rows of one organism page.
pub const PAGE_DEFAULT: usize = 256;
pub const PAGE_MAX: usize = 1024;
/// Time between copies, in multiples of the copy time: about 10% of the run while someone reads,
/// 1% otherwise. The floors bound the work for small worlds.
const SPACING_WATCHED: u32 = 9;
const SPACING_IDLE: u32 = 99;
const FLOOR_WATCHED: Duration = Duration::from_millis(100);
const FLOOR_IDLE: Duration = Duration::from_secs(1);
/// Time over which the speed of a world is measured.
const PACE_TIME: Duration = Duration::from_secs(60);

/// One committed state shared by all readers. It is never stepped: its organisms are re-sorted by
/// `(cell, id)`, while a live world may keep migrants and newborns out of order until the next tick.
pub struct View {
    world: World,
    /// Distinguishes different worlds that take the same slot at the same tick.
    pub epoch: u64,
    metrics: OnceLock<LifeMetrics>,
}

impl View {
    pub fn new(mut world: World, epoch: u64) -> Self {
        world.life.organisms.sort_by_key(|o| (o.cell, o.id));
        Self {
            world,
            epoch,
            metrics: OnceLock::new(),
        }
    }

    /// Copies a live world. Its organisms are lent out during the copy so that they can be copied in
    /// parallel, already in view order; the world itself is unchanged afterwards.
    fn copy(live: &mut World) -> Self {
        let organisms = std::mem::take(&mut live.life.organisms);
        let mut order: Vec<usize> = (0..organisms.len()).collect();
        order.sort_by_key(|&i| (organisms[i].cell, organisms[i].id));
        let (mut world, sorted) = rayon::join(
            || live.clone(),
            || order.par_iter().map(|&i| organisms[i].clone()).collect(),
        );
        live.life.organisms = organisms;
        world.life.organisms = sorted;
        Self {
            world,
            epoch: 0,
            metrics: OnceLock::new(),
        }
    }

    /// Counting clades takes over a second in a mature world, so all readers of a view share one
    /// result. Blocking: do not call it directly from an async task.
    pub fn life_metrics(&self) -> &LifeMetrics {
        self.metrics.get_or_init(|| self.life.metrics())
    }

    /// Index of the first organism in `cell`, or of the next populated cell when it is empty.
    pub fn first_in_cell(&self, cell: usize) -> usize {
        self.life.organisms.partition_point(|o| o.cell < cell)
    }

    /// One page of live organisms in `(cell, id)` order, optionally of a single cell.
    pub fn organisms(&self, cell: Option<usize>, offset: usize, limit: usize) -> OrganismPage {
        let (first, end) = match cell {
            Some(c) => (self.first_in_cell(c), self.first_in_cell(c + 1)),
            None => (0, self.life.organisms.len()),
        };
        let total = end - first;
        let from = first + offset.min(total);
        let to = from + limit.clamp(1, PAGE_MAX).min(end - from);
        let organisms: Vec<OrganismRow> = self.life.organisms[from..to]
            .iter()
            .map(|o| {
                let host = self.patho.hosts.get(&o.id);
                OrganismRow {
                    id: o.id,
                    cell: o.cell,
                    nodes: o.nodes,
                    position: o.position,
                    biomass: o.biomass,
                    generation: o.generation,
                    viral_load: host.map_or(0, |h| h.intracellular_mass()),
                    strain_epitopes: host
                        .iter()
                        .flat_map(|h| h.infections.iter().flatten())
                        .filter_map(|i| self.patho.arena.get(i.strain_id))
                        .map(|s| s.key.to_string())
                        .collect(),
                }
            })
            .collect();
        OrganismPage {
            tick: self.tick,
            cell,
            total,
            offset,
            next_offset: (to < end).then_some(to - first),
            organisms,
        }
    }

    /// Newest lineage rows of a world without a database, as a new world would store them.
    pub fn phylogeny(&self, limit: usize) -> Vec<PhylogenyRow> {
        let mut rows: BTreeMap<u64, PhylogenyRow> = self
            .life
            .organisms
            .iter()
            .map(|o| {
                let row = PhylogenyRow {
                    id: o.id,
                    parent_a: o.parent,
                    parent_b: o.second_parent,
                    birth_tick: o.birth_tick,
                    generation: o.generation,
                    genome_hash: format!("{:016x}", o.genome_hash()),
                };
                (o.id, row)
            })
            .collect();
        for r in &self.life.lineage_log {
            rows.entry(r.child_id).or_insert_with(|| PhylogenyRow {
                id: r.child_id,
                parent_a: r.parent_a,
                parent_b: r.parent_b,
                birth_tick: r.birth_tick,
                generation: r.generation,
                genome_hash: format!("{:016x}", r.genome_hash),
            });
        }
        rows.into_values().rev().take(limit).collect()
    }

    /// Live organisms and plants in each cell. A plant is what macro frames list as flora:
    /// sessile flora, or an anchored organism that carries a sway solver (counted in both arrays).
    pub fn cell_counts(&self) -> CellCounts {
        let mut organisms = vec![0u32; CELLS];
        let mut plants = vec![0u32; CELLS];
        for o in &self.life.organisms {
            organisms[o.cell % CELLS] += 1;
            if o.sessile_anchored && o.modal_sway.is_some() {
                plants[o.cell % CELLS] += 1;
            }
        }
        for f in self.life.sessile_flora.iter() {
            plants[usize::from(f.cell) % CELLS] += 1;
        }
        CellCounts {
            tick: self.tick,
            cells: CELLS,
            total_organisms: organisms.iter().sum(),
            total_plants: plants.iter().sum(),
            organisms,
            plants,
        }
    }
}

impl std::ops::Deref for View {
    type Target = World;
    fn deref(&self) -> &World {
        &self.world
    }
}

#[derive(Serialize)]
pub struct OrganismRow {
    pub id: u64,
    pub cell: usize,
    pub nodes: usize,
    pub position: [f64; 3],
    pub biomass: i64,
    pub generation: u32,
    /// Intracellular replicator load in micromoles, as in microscopy frames.
    pub viral_load: i64,
    /// 64-bit receptor keys as decimal strings, because JSON numbers lose bits above 2^53.
    pub strain_epitopes: Vec<String>,
}

#[derive(Serialize)]
pub struct OrganismPage {
    pub tick: u64,
    pub cell: Option<usize>,
    /// Organisms that match, over all pages.
    pub total: usize,
    pub offset: usize,
    pub next_offset: Option<usize>,
    pub organisms: Vec<OrganismRow>,
}

#[derive(Serialize)]
pub struct CellCounts {
    pub tick: u64,
    pub cells: usize,
    pub total_organisms: u32,
    pub total_plants: u32,
    pub organisms: Vec<u32>,
    pub plants: Vec<u32>,
}

/// The published view of one live world.
pub struct Slot {
    pub name: String,
    view: RwLock<Arc<View>>,
    watched: AtomicBool,
    /// When the last copy was finished and the expected time of the next one.
    last: Mutex<(Instant, Duration)>,
    /// When which tick was published: the last minute and one before it.
    pace: Mutex<VecDeque<(Instant, u64)>>,
    /// The two newest ticks at which the world was stored in full.
    stored: Mutex<[Option<u64>; 2]>,
    stopped: AtomicBool,
}

impl Slot {
    pub fn new(w: &mut World, name: &str) -> Self {
        let start = Instant::now();
        let view = Arc::new(View::copy(w));
        Self {
            name: name.into(),
            view: RwLock::new(view),
            watched: AtomicBool::new(false),
            last: Mutex::new((Instant::now(), start.elapsed())),
            pace: Mutex::new([(Instant::now(), w.tick)].into()),
            stored: Mutex::default(),
            stopped: AtomicBool::new(false),
        }
    }

    /// The world was stored in full at `tick`.
    pub fn stored(&self, tick: u64) {
        let mut stored = self.stored.lock().unwrap_or_else(|e| e.into_inner());
        if stored[0] != Some(tick) {
            *stored = [Some(tick), stored[0]];
        }
    }

    /// The newest full copy that is not later than `tick`, the one of a view.
    pub fn newest_stored(&self, tick: u64) -> Option<u64> {
        let stored = *self.stored.lock().unwrap_or_else(|e| e.into_inner());
        stored.into_iter().flatten().find(|&t| t <= tick)
    }

    /// The world will not go on.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    /// Ticks per second over the last minute, unknown in the first one.
    pub fn pace(&self) -> Option<f64> {
        if self.is_stopped() {
            return Some(0.0);
        }
        speed(&self.pace.lock().unwrap_or_else(|e| e.into_inner()), Instant::now())
    }

    pub fn read(&self) -> Arc<View> {
        self.watched.store(true, Ordering::Relaxed);
        // A poisoned lock still holds a complete view: only a pointer is swapped under it.
        self.view.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn publish(&self, w: &mut World) {
        let start = Instant::now();
        self.watched.store(false, Ordering::Relaxed);
        let next = Arc::new(View::copy(w));
        let old = std::mem::replace(
            &mut *self.view.write().unwrap_or_else(|e| e.into_inner()),
            next,
        );
        // Freeing a large world takes a third of the copy time; keep it off the simulation thread.
        rayon::spawn(move || drop(old));
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        *last = (Instant::now(), expected(last.1, start.elapsed()));
        let mut pace = self.pace.lock().unwrap_or_else(|e| e.into_inner());
        while pace.get(1).is_some_and(|(at, _)| last.0 - *at >= PACE_TIME) {
            pace.pop_front();
        }
        pace.push_back((last.0, w.tick));
    }

    /// Whether a new copy fits the time share of this world, one of `worlds` that take turns.
    pub fn due(&self, worlds: u32) -> bool {
        let (at, cost) = *self.last.lock().unwrap_or_else(|e| e.into_inner());
        at.elapsed() >= spacing(self.watched.load(Ordering::Relaxed), cost, worlds)
    }
}

/// One copy slowed down by other work must not hold back the next one for long, so the expected
/// time at most doubles from copy to copy.
fn expected(last: Duration, took: Duration) -> Duration {
    took.min((last * 2).max(Duration::from_millis(1)))
}

fn speed(pace: &VecDeque<(Instant, u64)>, now: Instant) -> Option<f64> {
    // The newest of the samples that are a minute old; later ones cannot tell about a minute yet.
    let from = pace.iter().rev().find(|(at, _)| now - *at >= PACE_TIME)?;
    let to = pace.back()?;
    Some(to.1.saturating_sub(from.1) as f64 / (now - from.0).as_secs_f64())
}

fn spacing(watched: bool, cost: Duration, worlds: u32) -> Duration {
    let (factor, floor) = if watched {
        (SPACING_WATCHED, FLOOR_WATCHED)
    } else {
        (SPACING_IDLE, FLOOR_IDLE)
    };
    (cost * factor * worlds).max(floor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::chemistry::Pool;

    /// A world with 600 organisms in 60 cells, out of order as after a migration.
    fn crowded() -> World {
        let mut w = World::new(812).unwrap();
        let founder = w.life.organisms[0].clone();
        for i in 0..600usize {
            let mut o = founder.clone();
            o.id = 10_000 + ((i * 7) % 600) as u64;
            o.cell = 100 + (i * 13) % 60;
            w.life.organisms.push(o);
        }
        w
    }

    #[test]
    fn speed_is_that_of_the_last_minute() {
        let start = Instant::now();
        let at = |s: u64| start + Duration::from_secs(s);
        let pace: VecDeque<_> = [(at(0), 100), (at(30), 400), (at(70), 800)].into();
        assert_eq!(speed(&pace, at(59)), None);
        assert_eq!(speed(&pace, at(70)), Some(10.0));
        // A world that hangs gets slower with every second.
        assert_eq!(speed(&pace, at(110)), Some(5.0));
        assert_eq!(speed(&pace, at(1000)), Some(0.0));
    }

    #[test]
    fn the_newest_stored_copy_is_never_later_than_the_view() {
        let slot = Slot::new(&mut World::new(812).unwrap(), "main");
        assert_eq!(slot.newest_stored(9000), None);
        slot.stored(0);
        slot.stored(8192);
        slot.stored(8192);
        assert_eq!([8191, 8192, 9000].map(|t| slot.newest_stored(t)), [Some(0), Some(8192), Some(8192)]);
        assert_eq!(slot.pace(), None);
        slot.stop();
        assert_eq!(slot.pace(), Some(0.0));
    }

    #[test]
    fn a_copy_is_sorted_and_leaves_the_live_world_unchanged() {
        let mut w = crowded();
        let ids: Vec<u64> = w.life.organisms.iter().map(|o| o.id).collect();
        let before = w.hash().unwrap();
        let slot = Slot::new(&mut w, "main");
        slot.publish(&mut w);
        assert_eq!(w.hash().unwrap(), before);
        assert!(w.life.organisms.iter().map(|o| o.id).eq(ids));

        let view = slot.read();
        assert!(view
            .life
            .organisms
            .windows(2)
            .all(|p| (p[0].cell, p[0].id) < (p[1].cell, p[1].id)));
        w.life.organisms.sort_by_key(|o| (o.cell, o.id));
        assert_eq!(view.hash().unwrap(), w.hash().unwrap());
    }

    #[test]
    fn a_reader_keeps_its_view_when_the_next_one_is_published() {
        let mut w = World::new(812).unwrap();
        let slot = Slot::new(&mut w, "main");
        let old = slot.read();
        for _ in 0..3 {
            w.step().unwrap();
        }
        slot.publish(&mut w);
        assert_eq!((old.tick, slot.read().tick), (0, 3));
    }

    #[test]
    fn organism_pages_cover_every_organism_once() {
        let mut w = crowded();
        let view = View::copy(&mut w);
        for (limit, pages) in [(1usize, 616usize), (100, 7), (616, 1), (PAGE_MAX, 1)] {
            let total = view.life.organisms.len();
            assert_eq!(total, 616);
            let (mut at, mut seen, mut n) = (Some(0), vec![], 0);
            while let Some(offset) = at {
                let page = view.organisms(None, offset, limit);
                assert_eq!((page.total, page.offset), (total, offset));
                assert!(page.organisms.len() <= limit);
                seen.extend(page.organisms.iter().map(|o| (o.cell, o.id)));
                at = page.next_offset;
                n += 1;
            }
            assert_eq!(n, pages, "limit {limit}");
            assert!(seen.iter().copied().eq(view.life.organisms.iter().map(|o| (o.cell, o.id))));
        }
        for (offset, limit) in [(616, 10), (usize::MAX, usize::MAX)] {
            let page = view.organisms(None, offset, limit);
            assert!(page.organisms.is_empty(), "{offset} {limit}");
            assert_eq!((page.total, page.next_offset), (616, None));
        }
        // A zero limit still moves on, so that a client cannot loop forever.
        assert_eq!(view.organisms(None, 0, 0).next_offset, Some(1));
    }

    #[test]
    fn organism_pages_are_capped() {
        let mut w = crowded();
        let founder = w.life.organisms[0].clone();
        for i in 0..PAGE_MAX as u64 {
            let mut o = founder.clone();
            o.id = 20_000 + i;
            w.life.organisms.push(o);
        }
        let page = View::copy(&mut w).organisms(None, 0, usize::MAX);
        assert_eq!(page.organisms.len(), PAGE_MAX);
        assert_eq!(page.next_offset, Some(PAGE_MAX));
    }

    #[test]
    fn organism_pages_filter_by_cell_and_agree_with_the_cell_counts() {
        let mut w = crowded();
        let view = View::copy(&mut w);
        let counts = view.cell_counts();
        assert_eq!((counts.organisms.len(), counts.plants.len()), (CELLS, CELLS));
        assert_eq!(counts.total_organisms, 616);
        for cell in [0, 99, 100, 131, 159, 160, CELLS - 1] {
            let page = view.organisms(Some(cell), 0, PAGE_MAX);
            assert_eq!(page.total, counts.organisms[cell] as usize, "{cell}");
            assert!(page.organisms.iter().all(|o| o.cell == cell));
            assert!(page.next_offset.is_none());
        }
        let second = view.organisms(Some(131), 4, 3);
        assert_eq!(
            (second.total, second.organisms.len(), second.next_offset),
            (10, 3, Some(7))
        );
    }

    #[test]
    fn plants_are_counted_as_macro_frames_list_them() {
        let mut w = World::new(812).unwrap();
        let view = View::copy(&mut w);
        let expected = view.life.sessile_flora.len()
            + view
                .life
                .organisms
                .iter()
                .filter(|o| o.sessile_anchored && o.modal_sway.is_some())
                .count();
        assert_eq!(view.cell_counts().total_plants as usize, expected);
    }

    #[test]
    fn organism_rows_carry_viral_load_and_exact_epitopes() {
        let mut w = World::new(828).unwrap();
        let strain = w
            .patho
            .arena
            .insert_custom(sim_patho::MobileStrain::new_excised(
                0,
                0,
                0x9E37_79B9_7F4A_7C15,
                0,
                [None, None],
            ))
            .unwrap();
        let host = w.life.organisms.iter().find(|o| o.biomass > 1).unwrap().id;
        w.patho
            .inoculate_host(host, strain, 1, false, Pool::Living, &mut w.ledger)
            .unwrap();
        let key = w.patho.arena.get(strain).unwrap().key;
        let page = View::copy(&mut w).organisms(None, 0, PAGE_MAX);
        for row in &page.organisms {
            if row.id == host {
                assert_eq!(row.viral_load, w.patho.hosts[&host].intracellular_mass());
                assert!(row.viral_load > 0);
                assert_eq!(row.strain_epitopes, [key.to_string()]);
            } else {
                assert_eq!((row.viral_load, row.strain_epitopes.len()), (0, 0));
            }
        }
    }

    #[test]
    fn copies_take_a_bounded_share_of_the_run() {
        let cost = Duration::from_millis(25);
        assert_eq!(spacing(true, cost, 1), Duration::from_millis(225));
        assert_eq!(spacing(true, cost, 3), 3 * spacing(true, cost, 1));
        assert_eq!(spacing(true, Duration::ZERO, 1), FLOOR_WATCHED);
        assert_eq!(spacing(false, Duration::ZERO, 1), FLOOR_IDLE);
        assert!(spacing(false, cost, 1) > spacing(true, cost, 1));
        assert_eq!(expected(cost, 2 * cost), 2 * cost);
        assert_eq!(expected(cost, 40 * cost), 2 * cost);
        assert_eq!(expected(2 * cost, cost), cost);
        assert!(expected(Duration::ZERO, cost) > Duration::ZERO);
    }
}
