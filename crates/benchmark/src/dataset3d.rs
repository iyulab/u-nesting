//! 3D benchmark dataset types and generators.
//!
//! [`Dataset3D::generate`] gives the instances the three-dimensional bin
//! packing literature reports on, box for box: Martello, Pisinger & Vigo,
//! "The three-dimensional bin packing problem", Operations Research 48(2),
//! 2000. The class definitions are also in Crainic, Perboli & Tadei, "Extreme
//! point-based heuristics for three-dimensional bin packing", INFORMS Journal
//! on Computing 20(3), 2008, section 6.
//!
//! Dimensions follow the paper's naming and order -- width, height, depth --
//! and height is taken as the vertical axis. The engine reads a box as
//! `[width, depth, height]`; [`Item3D::engine_dimensions`] and
//! [`Dataset3D::engine_bin`] give the values in that order.

use serde::{Deserialize, Serialize};

/// Information about a 3D benchmark dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dataset3DInfo {
    /// Dataset name
    pub name: String,
    /// Instance class (MPV1-8, etc.)
    pub instance_class: InstanceClass,
    /// Number of items
    pub num_items: usize,
    /// Bin dimensions `[W, H, D]`: width, height (vertical), depth.
    pub bin_dimensions: [f64; 3],
    /// Lower bound on bins needed (if known)
    pub lower_bound: Option<usize>,
    /// Best known solution (bins used, if known)
    pub best_known: Option<usize>,
}

/// A 3D bin packing benchmark dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dataset3D {
    /// Dataset name
    pub name: String,
    /// Instance class
    pub instance_class: InstanceClass,
    /// Items to be packed
    pub items: Vec<Item3D>,
    /// Bin dimensions `[W, H, D]`: width, height (vertical), depth.
    pub bin_dimensions: [f64; 3],
    /// Lower bound on bins needed (if known)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lower_bound: Option<usize>,
    /// Best known solution (bins used, if known)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_known: Option<usize>,
}

impl Dataset3D {
    /// Returns dataset information.
    pub fn info(&self) -> Dataset3DInfo {
        Dataset3DInfo {
            name: self.name.clone(),
            instance_class: self.instance_class,
            num_items: self.items.len(),
            bin_dimensions: self.bin_dimensions,
            lower_bound: self.lower_bound,
            best_known: self.best_known,
        }
    }

    /// Total volume of all items.
    pub fn total_item_volume(&self) -> f64 {
        self.items.iter().map(|i| i.volume()).sum()
    }

    /// Bin volume.
    pub fn bin_volume(&self) -> f64 {
        self.bin_dimensions[0] * self.bin_dimensions[1] * self.bin_dimensions[2]
    }

    /// The bin as the engine reads a container: `(width, depth, height)`.
    pub fn engine_bin(&self) -> (f64, f64, f64) {
        let [w, h, d] = self.bin_dimensions;
        (w, d, h)
    }

    /// Theoretical lower bound based on volume.
    pub fn volume_lower_bound(&self) -> usize {
        (self.total_item_volume() / self.bin_volume()).ceil() as usize
    }
}

/// A 3D item (box) to be packed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Item3D {
    /// Item ID
    pub id: usize,
    /// Dimensions `[w, h, d]`: width, height (vertical), depth.
    pub dimensions: [f64; 3],
    /// Quantity (demand)
    #[serde(default = "default_quantity")]
    pub quantity: usize,
    /// Allowed orientations
    #[serde(default = "default_orientations")]
    pub allowed_orientations: OrientationConstraint,
}

fn default_quantity() -> usize {
    1
}

fn default_orientations() -> OrientationConstraint {
    OrientationConstraint::Any
}

impl Item3D {
    /// Creates a new item.
    pub fn new(id: usize, width: f64, height: f64, depth: f64) -> Self {
        Self {
            id,
            dimensions: [width, height, depth],
            quantity: 1,
            allowed_orientations: OrientationConstraint::Any,
        }
    }

    /// Sets the quantity.
    pub fn with_quantity(mut self, quantity: usize) -> Self {
        self.quantity = quantity;
        self
    }

    /// Sets the orientation constraint.
    pub fn with_orientations(mut self, orientations: OrientationConstraint) -> Self {
        self.allowed_orientations = orientations;
        self
    }

    /// Item volume.
    pub fn volume(&self) -> f64 {
        self.dimensions[0] * self.dimensions[1] * self.dimensions[2] * self.quantity as f64
    }

    /// Width.
    pub fn width(&self) -> f64 {
        self.dimensions[0]
    }

    /// Height.
    pub fn height(&self) -> f64 {
        self.dimensions[1]
    }

    /// Depth.
    pub fn depth(&self) -> f64 {
        self.dimensions[2]
    }

    /// The box as the engine reads one: `(width, depth, height)`, height
    /// vertical -- the axis an upright box keeps.
    pub fn engine_dimensions(&self) -> (f64, f64, f64) {
        (self.width(), self.depth(), self.height())
    }
}

/// Orientation constraints for 3D items.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum OrientationConstraint {
    /// Any of 6 axis-aligned orientations allowed
    Any,
    /// Only upright orientations (height stays vertical)
    Upright,
    /// Fixed orientation only
    Fixed,
}

/// The classes of the literature. A box of `MPV1` to `MPV5` is of the class's
/// own type with probability 60 % and of each other type with 10 %; the bin is
/// a cube of [`bin_dimension`](Self::bin_dimension). All sizes are integers.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum InstanceClass {
    /// Mostly type 1: w in `[1, W/2]`, h in `[2H/3, H]`, d in `[2D/3, D]`
    MPV1,
    /// Mostly type 2: w in `[2W/3, W]`, h in `[1, H/2]`, d in `[2D/3, D]`
    MPV2,
    /// Mostly type 3: w in `[2W/3, W]`, h in `[2H/3, H]`, d in `[1, D/2]`
    MPV3,
    /// Mostly type 4: every side in the upper half of the bin's
    MPV4,
    /// Mostly type 5: every side in the lower half of the bin's
    MPV5,
    /// Berkey-Wang: every side in `[1, 10]`, bin 10
    BW6,
    /// Berkey-Wang: every side in `[1, 35]`, bin 40
    BW7,
    /// Berkey-Wang: every side in `[1, 100]`, bin 100
    BW8,
}

impl InstanceClass {
    /// Returns a string identifier for the class.
    pub fn id(&self) -> &'static str {
        match self {
            InstanceClass::MPV1 => "MPV1",
            InstanceClass::MPV2 => "MPV2",
            InstanceClass::MPV3 => "MPV3",
            InstanceClass::MPV4 => "MPV4",
            InstanceClass::MPV5 => "MPV5",
            InstanceClass::BW6 => "BW6",
            InstanceClass::BW7 => "BW7",
            InstanceClass::BW8 => "BW8",
        }
    }

    /// All instance classes.
    pub fn all() -> [InstanceClass; 8] {
        [
            InstanceClass::MPV1,
            InstanceClass::MPV2,
            InstanceClass::MPV3,
            InstanceClass::MPV4,
            InstanceClass::MPV5,
            InstanceClass::BW6,
            InstanceClass::BW7,
            InstanceClass::BW8,
        ]
    }

    /// The side of the class's cubic bin.
    pub fn bin_dimension(&self) -> u32 {
        match self {
            InstanceClass::BW6 => 10,
            InstanceClass::BW7 => 40,
            _ => 100,
        }
    }

    /// The type most boxes are of, for the classes that mix types.
    fn main_type(&self) -> Option<u32> {
        match self {
            InstanceClass::MPV1 => Some(1),
            InstanceClass::MPV2 => Some(2),
            InstanceClass::MPV3 => Some(3),
            InstanceClass::MPV4 => Some(4),
            InstanceClass::MPV5 => Some(5),
            InstanceClass::BW6 | InstanceClass::BW7 | InstanceClass::BW8 => None,
        }
    }
}

/// The `lrand48` sequence, which the literature's instances are drawn from.
struct Rand48(u64);

impl Rand48 {
    fn new(seed: u32) -> Self {
        Self(u64::from(seed) << 16 | 0x330E)
    }

    /// The next integer in `[lo, hi]`.
    fn in_range(&mut self, (lo, hi): (u32, u32)) -> u32 {
        self.0 = self.0.wrapping_mul(0x5_DEEC_E66D).wrapping_add(0xB) & 0xFFFF_FFFF_FFFF;
        (self.0 >> 17) as u32 % (hi - lo + 1) + lo
    }
}

impl Dataset3D {
    /// Instance `instance` of `num_items` boxes of `class`. The literature
    /// reports means over instances 1 to 10 of 50, 100, 150 and 200 boxes.
    /// Boxes keep their orientation.
    pub fn generate(class: InstanceClass, num_items: usize, instance: u32) -> Self {
        let bin = class.bin_dimension();
        let mut rng = Rand48::new(instance + num_items as u32);
        let small = (1, bin / 2);
        let large = (2 * bin / 3, bin);
        let half = (bin / 2, bin);
        let items = (0..num_items)
            .map(|id| {
                let ranges = match class.main_type() {
                    // A draw of 1 to 5 names the type; 6 to 10 is the class's own.
                    Some(own) => match Some(rng.in_range((1, 10)))
                        .filter(|t| *t <= 5)
                        .unwrap_or(own)
                    {
                        1 => [small, large, large],
                        2 => [large, small, large],
                        3 => [large, large, small],
                        4 => [half; 3],
                        _ => [small; 3],
                    },
                    None => match class {
                        InstanceClass::BW6 => [(1, 10); 3],
                        InstanceClass::BW7 => [(1, 35); 3],
                        _ => [(1, 100); 3],
                    },
                };
                let [w, h, d] = ranges.map(|range| f64::from(rng.in_range(range)));
                Item3D::new(id, w, h, d).with_orientations(OrientationConstraint::Fixed)
            })
            .collect();
        Self {
            name: format!("{}_{bin}_n{num_items}_i{instance}", class.id()),
            instance_class: class,
            items,
            bin_dimensions: [f64::from(bin); 3],
            lower_bound: None,
            best_known: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes(dataset: &Dataset3D) -> Vec<[f64; 3]> {
        dataset.items.iter().map(|i| i.dimensions).collect()
    }

    /// Values of a second implementation of the published definitions.
    #[test]
    fn the_instances_are_those_of_the_literature() {
        let first = sizes(&Dataset3D::generate(InstanceClass::MPV1, 50, 1));
        assert_eq!(
            first[..4],
            [
                [39.0, 85.0, 72.0],
                [11.0, 84.0, 96.0],
                [36.0, 10.0, 34.0],
                [12.0, 76.0, 71.0]
            ]
        );
        let last = sizes(&Dataset3D::generate(InstanceClass::BW7, 200, 10));
        assert_eq!(
            last[197..],
            [[31.0, 29.0, 28.0], [3.0, 18.0, 6.0], [22.0, 35.0, 4.0]]
        );
        let volumes = InstanceClass::all()
            .map(|class| Dataset3D::generate(class, 100, 3).total_item_volume());
        assert_eq!(
            volumes,
            [
                21_206_608.0,
                19_830_678.0,
                20_821_588.0,
                34_823_713.0,
                12_874_763.0,
                17_328.0,
                556_453.0,
                14_304_278.0
            ]
        );
    }

    #[test]
    fn a_class_mixes_the_types_around_its_own() {
        let boxes: Vec<_> = (1..=10)
            .flat_map(|i| sizes(&Dataset3D::generate(InstanceClass::MPV5, 200, i)))
            .collect();
        let small = boxes.iter().filter(|b| b.iter().all(|s| *s < 50.0)).count();
        let share = small as f64 / boxes.len() as f64;
        assert!((0.55..0.65).contains(&share), "{share}");
    }
}
