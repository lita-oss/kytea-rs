/// LIBLINEAR solver code as stored in a KyTea model.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Solver(u8);

impl Solver {
    pub const fn new(value: u8) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

/// Value of the constant bias feature. A negative value disables it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bias(f64);

impl Bias {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Stopping tolerance for classifier training.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerance(f64);

impl Tolerance {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Penalty for a misclassified training example.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost(f64);

impl Cost {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// One-based index of a sparse feature.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FeatureIndex(u32);

impl FeatureIndex {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Value of a sparse feature in one example.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureValue(f64);

impl FeatureValue {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Number of feature columns in a problem or model.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FeatureCount(u32);

impl FeatureCount {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Factor applied to the training cost for a class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassWeight(f64);

impl ClassWeight {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Learned coefficient for a model feature and class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coefficient(f64);

impl Coefficient {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Linear decision value returned for a class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecisionValue(f64);

impl DecisionValue {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Predicted probability for a class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Probability(f64);

impl Probability {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// Seed for the GNU C Library random sequence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RandomSeed(u32);

impl RandomSeed {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Value returned by the GNU C Library random sequence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RandomValue(u32);

impl RandomValue {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Number of folds in cross-validation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FoldCount(u32);

impl FoldCount {
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Solver {
    /// Returns the solver name used in LIBLINEAR text models, if recognized.
    pub fn name(self) -> Option<&'static str> {
        SOLVER_NAMES.get(usize::from(self.0)).copied()
    }

    /// Looks up a solver by its case-sensitive LIBLINEAR text model name.
    pub fn from_name(name: &str) -> Option<Self> {
        SOLVER_NAMES
            .iter()
            .position(|&candidate| candidate == name)
            .and_then(|index| u8::try_from(index).ok())
            .map(Self::new)
    }
}

const SOLVER_NAMES: [&str; 8] = [
    "L2R_LR",
    "L2R_L2LOSS_SVC_DUAL",
    "L2R_L2LOSS_SVC",
    "L2R_L1LOSS_SVC_DUAL",
    "MCSVM_CS",
    "L1R_L2LOSS_SVC",
    "L1R_LR",
    "L2R_LR_DUAL",
];
