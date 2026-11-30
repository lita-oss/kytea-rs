use super::{Bias, Coefficient, FeatureCount, Model, Solver, format_to_buffer, weight_columns};

use crate::ClassLabel;

use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::num::NonZeroUsize;
use std::path::Path;
use std::str::{FromStr, SplitWhitespace};

impl Model {
    pub fn save<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let mut wtr = BufWriter::new(File::create(path)?);
        self.write(&mut wtr)?;
        wtr.flush()
    }

    pub fn write<W: Write>(&self, mut wtr: W) -> io::Result<()> {
        let rows = row_count(self.feature_count, self.bias)?;
        let columns = self
            .weight_columns()
            .filter(|columns| rows.checked_mul(columns.get()) == Some(self.weights.len()))
            .ok_or_else(|| invalid("linear model has inconsistent dimensions"))?
            .get();
        let solver = self
            .solver
            .name()
            .ok_or_else(|| invalid("unknown solver type"))?;

        writeln!(wtr, "solver_type {solver}")?;
        writeln!(wtr, "nr_class {}", self.labels.len())?;
        write!(wtr, "label")?;
        for label in &self.labels {
            write!(wtr, " {label}")?;
        }
        writeln!(wtr)?;
        writeln!(wtr, "nr_feature {}", self.feature_count.get())?;
        writeln!(wtr, "bias {}", Significant(self.bias.get()))?;
        writeln!(wtr, "w")?;
        for row in self.weights.chunks_exact(columns) {
            for weight in row {
                write!(wtr, "{} ", Significant(weight.get()))?;
            }
            writeln!(wtr)?;
        }
        Ok(())
    }

    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        Self::read(File::open(path)?)
    }

    pub fn read<R: Read>(mut rdr: R) -> io::Result<Self> {
        let mut text = String::new();
        rdr.read_to_string(&mut text)?;
        let mut tokens = text.split_whitespace();
        let mut solver = None;
        let mut class_count = None;
        let mut feature_count = None;
        let mut bias = None;
        let mut labels = None;
        loop {
            match tokens.next() {
                Some("solver_type") => {
                    let token = tokens
                        .next()
                        .ok_or_else(|| invalid("missing solver type"))?;
                    solver = Some(
                        Solver::from_name(token).ok_or_else(|| invalid("unknown solver type"))?,
                    );
                }
                Some("nr_class") => {
                    let count = parse(&mut tokens, "invalid class count")?;
                    class_count = NonZeroUsize::new(count);
                }
                Some("nr_feature") => {
                    feature_count = Some(FeatureCount::new(parse(
                        &mut tokens,
                        "invalid feature count",
                    )?))
                }
                Some("bias") => bias = Some(Bias::new(parse(&mut tokens, "invalid bias")?)),
                Some("label") => {
                    let count = class_count.ok_or_else(|| invalid("missing class count"))?;
                    labels = Some(
                        (0..count.get())
                            .map(|_| parse(&mut tokens, "invalid class label").map(ClassLabel::new))
                            .collect::<io::Result<Vec<_>>>()?,
                    );
                }
                Some("w") => break,
                Some(_) => return Err(invalid("unknown field in linear model")),
                None => return Err(invalid("missing weights in linear model")),
            }
        }
        let solver = solver.ok_or_else(|| invalid("missing solver type"))?;
        let feature_count = feature_count.ok_or_else(|| invalid("missing feature count"))?;
        let bias = bias.ok_or_else(|| invalid("missing bias"))?;
        let class_count = class_count.ok_or_else(|| invalid("missing class count"))?;
        let labels = labels
            .filter(|labels| labels.len() == class_count.get())
            .ok_or_else(|| invalid("missing class labels"))?;
        let rows = row_count(feature_count, bias)?;
        let columns = weight_columns(class_count, solver).get();
        let count = rows
            .checked_mul(columns)
            .ok_or_else(|| invalid("invalid weight count"))?;
        let weights = (0..count)
            .map(|_| parse(&mut tokens, "invalid weight").map(Coefficient::new))
            .collect::<io::Result<Vec<_>>>()?;

        Ok(Self {
            solver,
            feature_count,
            bias,
            labels,
            weights,
        })
    }
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn row_count(features: FeatureCount, bias: Bias) -> io::Result<usize> {
    usize::try_from(features.get())
        .ok()
        .and_then(|features| features.checked_add(usize::from(bias.get() >= 0.0)))
        .ok_or_else(|| invalid("invalid feature count"))
}

fn parse<T: FromStr>(tokens: &mut SplitWhitespace<'_>, message: &'static str) -> io::Result<T> {
    tokens
        .next()
        .and_then(|token| token.parse().ok())
        .ok_or_else(|| invalid(message))
}

struct Significant(f64);

impl fmt::Display for Significant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_nan() {
            return f.write_str(if self.0.is_sign_negative() {
                "-nan"
            } else {
                "nan"
            });
        }
        if self.0.is_infinite() {
            return f.write_str(if self.0.is_sign_negative() {
                "-inf"
            } else {
                "inf"
            });
        }
        let mut buf = [0; 32];
        let rounded = format_to_buffer(&mut buf, format_args!("{:.15e}", self.0))?;
        let (mantissa, exponent) = rounded.split_once('e').ok_or(fmt::Error)?;
        let exponent: i32 = exponent.parse().map_err(|_| fmt::Error)?;

        if !(-4..16).contains(&exponent) {
            let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
            return write!(f, "{mantissa}e{exponent:+03}");
        }

        // The range above limits precision to 0 through 19.
        let precision = (15 - exponent) as usize;
        let decimal = format_to_buffer(&mut buf, format_args!("{:.*}", precision, self.0))?;
        let decimal = if precision == 0 {
            decimal
        } else {
            decimal.trim_end_matches('0').trim_end_matches('.')
        };
        f.write_str(decimal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::DUAL_L2_LOGISTIC;

    #[test]
    fn reads_model_with_one_class_and_no_features() {
        let contents = b"solver_type L2R_LR\nnr_class 1\nlabel 0\nnr_feature 0\nbias -1\nw\n";
        let model = Model::read(contents.as_slice()).unwrap();
        #[cfg(feature = "predict")]
        assert_eq!(model.predict(&[]), Some(ClassLabel::new(0)));
        assert!(model.weights.is_empty());

        let mut written = Vec::new();
        model.write(&mut written).unwrap();
        assert_eq!(written, contents);
    }

    #[test]
    fn writes_liblinear_model_text() {
        let model = Model {
            labels: [2, 1].map(ClassLabel::new).into(),
            weights: [1.23, 1.0e16, 1.0e-5, 1.0e-4].map(Coefficient::new).into(),
            feature_count: FeatureCount::new(3),
            bias: Bias::new(1.0),
            solver: DUAL_L2_LOGISTIC,
        };
        let mut bytes = Vec::new();
        model.write(&mut bytes).unwrap();
        assert_eq!(
            bytes,
            b"solver_type L2R_LR_DUAL\nnr_class 2\nlabel 2 1\nnr_feature 3\nbias 1\nw\n1.23 \n1e+16 \n1e-05 \n0.0001 \n"
        );
        let loaded = Model::read(bytes.as_slice()).unwrap();
        assert_eq!(loaded.weights, model.weights);
        assert_eq!(loaded.labels, model.labels);
        assert_eq!(loaded.feature_count, model.feature_count);
        assert_eq!(loaded.bias, model.bias);
        assert_eq!(loaded.solver, model.solver);
    }
}
