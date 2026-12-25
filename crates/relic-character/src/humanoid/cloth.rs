//! Lets a [`Sheet`] settle on the body as cloth: position-based dynamics (Müller et al.,
//! *Position Based Dynamics*, 2007) with a pattern cut a little larger than the body, so that the
//! excess buckles into folds.

use glam::Vec3;
use relic_core::math::hash;

use super::sheet::{PointMap, Sheet, SheetPoint, point_map};

const STEPS: usize = 36;
const SWEEPS: usize = 7;
/// Seconds per step.
const DT: f32 = 1.0 / 60.0;
/// Pull downwards in m/s². The full weight would need far more sweeps to carry; the folds come from
/// the excess of the pattern, and this only decides where it gathers.
const GRAVITY: f32 = 0.8;
/// Farthest a point slides over the body, in meters.
const TETHER: f32 = 0.022;

/// How a garment is cut and what it is made of.
pub(super) struct Cloth<F, G, H> {
    /// Closest the cloth gets to the skin at a point, in meters.
    pub(super) clearance: F,
    /// Extra length of the pattern at a point: `[along the height, around the body]`.
    pub(super) ease: G,
    /// Share of a point's motion that is taken away, `1.0` where the garment is fixed.
    pub(super) hold: H,
    /// Resistance to folding, `0.0..=1.0`.
    pub(super) stiffness: f32,
}

#[derive(Clone, Copy)]
struct Link {
    a: u16,
    b: u16,
    rest: f32,
}

impl Sheet {
    /// Simulates the sheet from where it is until it rests.
    pub(super) fn settle<F, G, H>(&mut self, cloth: &Cloth<F, G, H>)
    where
        F: Fn(&SheetPoint) -> f32,
        G: Fn(&SheetPoint) -> [f32; 2],
        H: Fn(&SheetPoint) -> f32,
    {
        let points = &self.points;
        let at = |i: u16| points[usize::from(i)].pos;
        let ease: Vec<[f32; 2]> = points.iter().map(&cloth.ease).collect();
        let clearance: Vec<f32> = points.iter().map(&cloth.clearance).collect();
        let free: Vec<f32> = points
            .iter()
            .map(|p| (1.0 - (cloth.hold)(p)).clamp(0.0, 1.0))
            .collect();

        // Edges keep the length of the pattern; the far corners of two triangles resist folding.
        let mut corners: PointMap<(u16, u16), u16> = point_map(points.len() * 3);
        let mut edges = Vec::with_capacity(points.len() * 3);
        let mut bends = Vec::with_capacity(points.len() * 3);
        for &[a, b, c] in &self.triangles {
            for (a, b, c) in [(a, b, c), (b, c, a), (c, a, b)] {
                let key = (a.min(b), a.max(b));
                if let Some(&d) = corners.get(&key) {
                    bends.push(Link {
                        a: c,
                        b: d,
                        rest: at(c).distance(at(d)),
                    });
                    continue;
                }
                corners.insert(key, c);
                let d = at(b) - at(a);
                let [up, around] =
                    [0, 1].map(|k| 1.0 + 0.5 * (ease[usize::from(a)][k] + ease[usize::from(b)][k]));
                let rest = Vec3::new(d.x * around, d.y * up, d.z * around).length();
                edges.push(Link { a, b, rest });
            }
        }

        let edges = in_waves(&edges, points.len());
        let bends = in_waves(&bends, points.len());

        let mut x: Vec<Vec3> = points.iter().map(|p| p.pos).collect();
        // Something has to decide which way the cloth buckles first.
        for (i, x) in x.iter_mut().enumerate() {
            *x += points[i].normal * (0.0012 * hash(i as i32, 61) * free[i]);
        }
        let mut v = vec![Vec3::ZERO; x.len()];
        for _ in 0..STEPS {
            let before = x.clone();
            for i in 0..x.len() {
                v[i].y -= GRAVITY * DT;
                x[i] += v[i] * (DT * free[i]);
            }
            for _ in 0..SWEEPS {
                for link in &edges {
                    pull(&mut x, &free, link, 1.0);
                }
                for link in &bends {
                    let (a, b) = (usize::from(link.a), usize::from(link.b));
                    // Only folding is resisted, not flattening.
                    if x[a].distance_squared(x[b]) < link.rest * link.rest {
                        pull(&mut x, &free, link, cloth.stiffness);
                    }
                }
                for (i, p) in points.iter().enumerate() {
                    let gap = (x[i] - p.skin).dot(p.normal);
                    if gap < clearance[i] {
                        x[i] += p.normal * (clearance[i] - gap);
                    }
                    let slid = x[i] - p.pos;
                    let far = slid.length();
                    if far > TETHER {
                        x[i] = p.pos + slid * (TETHER / far);
                    }
                }
            }
            for (i, p) in points.iter().enumerate() {
                v[i] = (x[i] - before[i]) * (0.85 / DT);
                // Friction on the skin.
                if (x[i] - p.skin).dot(p.normal) < clearance[i] + 0.0005 {
                    v[i] *= 0.35;
                }
            }
        }
        for (p, x) in self.points.iter_mut().zip(x) {
            p.pos = x;
        }
    }
}

/// Sorts `links` between `points` into waves: each link comes right after the last one that shares
/// a point with it.
///
/// Links that share no point can swap places without any change to the outcome, down to the last
/// bit. In the order of a mesh most links share a point with the one just before, and the
/// processor waits for the outcome of one pull to begin the next; those of a wave overlap.
fn in_waves(links: &[Link], points: usize) -> Vec<Link> {
    let mut next = vec![0_u32; points];
    let mut waves: Vec<(u32, Link)> = links
        .iter()
        .map(|link| {
            let (a, b) = (usize::from(link.a), usize::from(link.b));
            let wave = next[a].max(next[b]);
            next[a] = wave + 1;
            next[b] = wave + 1;
            (wave, *link)
        })
        .collect();
    waves.sort_by_key(|(wave, _)| *wave);
    waves.into_iter().map(|(_, link)| link).collect()
}

fn pull(x: &mut [Vec3], free: &[f32], link: &Link, stiffness: f32) {
    let (a, b) = (usize::from(link.a), usize::from(link.b));
    let share = free[a] + free[b];
    let d = x[b] - x[a];
    let length = d.length();
    if share <= 0.0 || length < 1e-7 {
        return;
    }
    let step = d * (stiffness * (length - link.rest) / (length * share));
    x[a] += step * free[a];
    x[b] -= step * free[b];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waves_pull_like_the_links_in_turn() {
        const POINTS: usize = 80;
        let r = |i: usize, k: i32| hash(i as i32, 7000 + k);
        let point = |i: usize, k: i32| (r(i, k) * POINTS as f32) as u16;
        let links: Vec<Link> = (0..900)
            .map(|i| Link {
                a: point(i, 0),
                b: point(i, 1),
                rest: r(i, 2),
            })
            .filter(|link| link.a != link.b)
            .collect();
        let free: Vec<f32> = (0..POINTS)
            .map(|i| (1.6 * r(i, 3) - 0.3).clamp(0.0, 1.0))
            .collect();
        let start: Vec<Vec3> = (0..POINTS)
            .map(|i| Vec3::new(r(i, 4), r(i, 5), r(i, 6)))
            .collect();
        let run = |links: &[Link]| {
            let mut x = start.clone();
            for link in links {
                pull(&mut x, &free, link, 0.7);
            }
            x
        };
        let waves = in_waves(&links, POINTS);
        assert_eq!(run(&waves), run(&links));
        // Every wave holds several links, or there would be no point in them.
        let shared = |pair: &[Link]| {
            let [p, q] = [pair[0], pair[1]].map(|l| [l.a, l.b]);
            p.iter().any(|i| q.contains(i))
        };
        let waits = waves.windows(2).filter(|pair| shared(pair)).count();
        assert!(waits * 10 < waves.len(), "{waits} of {}", waves.len());
    }
}
