//! Blind watches: the body that the lot falls on, and its way while a person looks at it.
//!
//! The simulation thread copies place, velocity and two speeds of the followed bodies after each step
//! and hands them over with the committed batch. Everything is added up when the answer arrives.
use anyhow::{ensure, Result};
use sim_life::{benthic_bbl_flow_factor, mechanics::DT, Organism};
use sim_world::World;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

/// Length of a watch, and the time in which it has to begin.
pub const TICKS: u64 = 256;
pub const BEGIN: u64 = 1024;
/// Ticks between two points of the paths.
pub const EVERY: u64 = 4;
/// Bodies that are followed at the same time.
pub const MOST: usize = 32;
/// Numbers in one stored point.
const COLUMNS: usize = 7;

/// The choice that anybody can repeat from the number of the log entry and the tick: a place among
/// `candidates`, counted from 0 by rising id.
pub fn draw(seq: u64, tick: u64, candidates: usize) -> (u64, usize) {
    let value = protocol::draw(seq, tick, 0, 0);
    (value, (value % candidates.max(1) as u64) as usize)
}

/// A followed body as it was after one tick.
#[derive(Clone, Copy, Debug)]
struct Step {
    tick: u64,
    cell: u16,
    /// Metres east and north of the middle of its cell, and above the zero level.
    at: [f64; 3],
    velocity: [f64; 3],
    own: f64,
    drift: f64,
    current: [f64; 2],
    bed: f64,
    sea: f64,
}

impl Step {
    fn of(w: &World, o: &Organism) -> Self {
        Self {
            tick: w.tick,
            cell: o.cell as u16,
            at: o.position,
            velocity: o.step_vel_ms,
            own: o.active_speed_ms,
            drift: o.drift_speed_ms,
            current: w.geo.ocean_current_uv(o.cell),
            bed: w.geo.elevation_m(o.cell, w.tick),
            sea: w.geo.sea_level_m(w.tick),
        }
    }

    /// The water at this place, which carries the body during the next tick.
    fn flow(&self) -> [f64; 2] {
        if self.bed >= self.sea {
            return [0.0; 2];
        }
        let factor = benthic_bbl_flow_factor((self.at[2] - self.bed).max(0.0));
        self.current.map(|c| c * factor)
    }
}

/// The way of one body from the tick at which its watch was opened.
pub struct Track {
    pub world: u32,
    pub organism: u64,
    /// The watch was opened at this tick, and nothing after the last one belongs to it.
    pub opened: u64,
    last: u64,
    steps: Mutex<Vec<Step>>,
    over: AtomicBool,
}

impl Track {
    /// Begins with the state that the choice was made from.
    pub fn new(world: u32, w: &World, o: &Organism) -> Self {
        Self {
            world,
            organism: o.id,
            opened: w.tick,
            last: w.tick + BEGIN + TICKS,
            steps: Mutex::new(vec![Step::of(w, o)]),
            over: AtomicBool::new(false),
        }
    }

    /// Whether nothing is added any more.
    pub fn is_over(&self) -> bool {
        self.over.load(Ordering::Acquire)
    }

    /// The way from one tick to the next, every `EVERY` ticks; `None` when a tick of it is missing.
    pub fn measured(&self, from: u64, to: u64) -> Option<Way> {
        let steps = self.steps.lock().unwrap_or_else(|e| e.into_inner());
        let first = steps.binary_search_by_key(&from, |s| s.tick).ok()?;
        let part = steps.get(first..=first + usize::try_from(to.checked_sub(from)?).ok()?)?;
        (part.last()?.tick == to).then(|| Way::of(part))
    }

    /// The last tick at which the body was seen awake.
    pub fn seen_until(&self) -> u64 {
        let steps = self.steps.lock().unwrap_or_else(|e| e.into_inner());
        steps.last().map_or(self.opened, |s| s.tick)
    }
}

/// Points in hundredths of a millimetre: three numbers for the body and two for the water, east,
/// north and up from the start; then the way by its own force and the way with the water until here.
#[derive(Clone, Debug, PartialEq)]
pub struct Way(Vec<[i32; COLUMNS]>);

impl Way {
    fn of(steps: &[Step]) -> Self {
        let (mut body, mut water, mut own, mut drift) = ([0.0; 3], [0.0; 2], 0.0, 0.0);
        let point = |body: [f64; 3], water: [f64; 2], own: f64, drift: f64| {
            let all = [body[0], body[1], body[2], water[0], water[1], own, drift];
            all.map(|m| (m * 1e5).round() as i32)
        };
        let mut points = vec![point(body, water, own, drift)];
        for (k, two) in steps.windows(2).enumerate() {
            let (a, b) = (&two[0], &two[1]);
            for i in 0..2 {
                // In a new cell the place counts from another middle, so its velocity tells the way.
                body[i] += match a.cell == b.cell {
                    true => b.at[i] - a.at[i],
                    false => b.velocity[i] * DT,
                };
                water[i] += a.flow()[i] * DT;
            }
            body[2] = b.at[2] - steps[0].at[2];
            own += b.own * DT;
            drift += b.drift * DT;
            if (k as u64 + 1) % EVERY == 0 {
                points.push(point(body, water, own, drift));
            }
        }
        Self(points)
    }

    fn last(&self) -> &[i32; COLUMNS] {
        self.0.last().expect("a way has its first point")
    }

    pub fn own_mm(&self) -> f64 {
        mm(self.last()[5])
    }

    pub fn water_mm(&self) -> f64 {
        mm(self.last()[6])
    }

    pub fn rose_mm(&self) -> f64 {
        mm(self.last()[2])
    }

    pub fn body_path(&self) -> Vec<[f64; 3]> {
        self.0.iter().map(|p| [p[0], p[1], p[2]].map(mm)).collect()
    }

    /// The way of a drop of water. It stays at its height.
    pub fn water_path(&self) -> Vec<[f64; 3]> {
        self.0.iter().map(|p| [p[3], p[4], 0].map(mm)).collect()
    }

    /// Little-endian, point after point: what the log stores.
    pub fn bytes(&self) -> Vec<u8> {
        self.0.iter().flatten().flat_map(|n| n.to_le_bytes()).collect()
    }

    pub fn read(bytes: &[u8]) -> Result<Self> {
        const POINT: usize = 4 * COLUMNS;
        ensure!(!bytes.is_empty() && bytes.len() % POINT == 0, "a stored way is damaged");
        let number = |p: &[u8], k: usize| i32::from_le_bytes([p[4 * k], p[4 * k + 1], p[4 * k + 2], p[4 * k + 3]]);
        let points = bytes.chunks(POINT).map(|p| std::array::from_fn(|k| number(p, k)));
        Ok(Self(points.collect()))
    }
}

fn mm(hundredths: i32) -> f64 {
    f64::from(hundredths) / 100.0
}

// ------------------------------------------------------------------ on the simulation thread

/// Where opened watches wait for the simulation thread, which takes them between two batches.
#[derive(Default)]
pub struct Watched(Mutex<Vec<Arc<Track>>>);

impl Watched {
    pub fn follow(&self, track: Arc<Track>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(track);
    }

    /// Adds those that are new to the followed ones.
    pub fn take(&self, followed: &mut Vec<Followed>) {
        let mut new = self.0.lock().unwrap_or_else(|e| e.into_inner());
        followed.extend(new.drain(..).map(|track| {
            let cell = track.steps.lock().unwrap_or_else(|e| e.into_inner())[0].cell;
            Followed {
                track,
                cell: usize::from(cell),
                steps: vec![],
                lost: false,
            }
        }));
    }
}

/// A body that the simulation thread copies after each step.
pub struct Followed {
    track: Arc<Track>,
    cell: usize,
    steps: Vec<Step>,
    lost: bool,
}

impl Followed {
    pub fn world(&self) -> u32 {
        self.track.world
    }

    /// Call after every step of its world.
    pub fn observe(&mut self, w: &World) {
        if self.lost || w.tick <= self.track.opened || w.tick > self.track.last {
            return;
        }
        let (all, id) = (&w.life.organisms, self.track.organism);
        // They lie by place and id. Only when it left its place, or is gone, are they gone through.
        let at = all.binary_search_by_key(&(self.cell, id), |o| (o.cell, o.id)).ok();
        match at.map(|i| &all[i]).or_else(|| all.iter().find(|o| o.id == id)) {
            Some(o) => {
                self.cell = o.cell;
                self.steps.push(Step::of(w, o));
            }
            None => self.lost = true,
        }
    }

    /// Makes the ticks of a committed batch public. False when there is nothing more to follow.
    pub fn hand_over(&mut self, tick: u64) -> bool {
        self.track.steps.lock().unwrap_or_else(|e| e.into_inner()).append(&mut self.steps);
        if self.lost || tick >= self.track.last {
            self.end();
            return false;
        }
        true
    }

    /// Its world does not go on.
    pub fn end(&self) {
        self.track.over.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn followed(w: &World, k: usize) -> (Arc<Track>, Followed) {
        let track = Arc::new(Track::new(0, w, &w.life.organisms[k]));
        let watched = Watched::default();
        watched.follow(track.clone());
        let mut all = vec![];
        watched.take(&mut all);
        (track, all.pop().unwrap())
    }

    #[test]
    fn a_way_is_the_sum_of_its_ticks() {
        let mut w = World::new(812).unwrap();
        w.advance(1500).unwrap();
        // Of 20 bodies, wherever they go.
        let step = w.life.organisms.len().div_ceil(20);
        let mut all: Vec<_> = (0..w.life.organisms.len()).step_by(step).map(|k| followed(&w, k)).collect();
        let mut sums = vec![(0.0, 0.0); all.len()];
        let mut there = vec![true; all.len()];
        let start: Vec<[f64; 3]> = all.iter().map(|(t, _)| t.steps.lock().unwrap()[0].at).collect();
        let mut moved = 0;
        for n in 1..=TICKS {
            w.step().unwrap();
            for (k, (track, f)) in all.iter_mut().enumerate() {
                f.observe(&w);
                if n % 50 == 0 || n == TICKS {
                    f.hand_over(w.tick);
                }
                match w.life.organisms.iter().find(|o| o.id == track.organism) {
                    Some(o) => {
                        sums[k].0 += o.active_speed_ms * DT;
                        sums[k].1 += o.drift_speed_ms * DT;
                    }
                    None => there[k] = false,
                }
            }
        }
        for (k, (track, _)) in all.iter().enumerate() {
            let way = track.measured(1500, 1500 + TICKS);
            assert_eq!((way.is_some(), track.is_over()), (there[k], !there[k]));
            let Some(way) = way else { continue };
            assert!((way.own_mm() - 1000.0 * sums[k].0).abs() < 0.006);
            assert!((way.water_mm() - 1000.0 * sums[k].1).abs() < 0.006);
            assert_eq!((way.body_path().len(), way.water_path().len()), (65, 65));
            assert_eq!(way.body_path()[0], [0.0; 3]);
            let steps = track.steps.lock().unwrap();
            let end = steps.last().unwrap();
            assert!((way.rose_mm() - 1000.0 * (end.at[2] - start[k][2])).abs() < 0.006);
            if steps.iter().all(|s| s.cell == steps[0].cell) {
                assert!((way.body_path()[64][0] - 1000.0 * (end.at[0] - start[k][0])).abs() < 0.006);
            }
            moved += usize::from(way.water_mm() > 1.0);
            // The water along the way is what the engine calls the drift of the body.
            for two in steps.windows(2) {
                let [east, north] = two[0].flow();
                assert!((east.hypot(north) - two[1].drift).abs() < 2e-4 || two[1].drift == 0.0, "{two:?}");
            }
            assert_eq!(Way::read(&way.bytes()).unwrap(), way);
        }
        assert!(moved > 0);
        // A part of the watch, and ticks that nobody saw.
        let k = there.iter().position(|t| *t).unwrap();
        assert_eq!(all[k].0.measured(1600, 1610).unwrap().body_path().len(), 3);
        assert!(all[k].0.measured(1499, 1510).is_none() && all[k].0.measured(1700, 1757).is_none());
        assert_eq!(all[k].0.seen_until(), 1500 + TICKS);
        assert!(Way::read(&[0; 27]).is_err() && Way::read(&[]).is_err());
    }

    #[test]
    fn everybody_gets_the_same_body_for_a_number_and_a_tick() {
        // The first example of the contract.
        assert_eq!(draw(464, 40_960, 8192), (0xe453_cf2b_4dc7_771a, 5914));
        assert_eq!(draw(1, 1, 1).1, 0);
    }
}
