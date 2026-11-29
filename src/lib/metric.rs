use crate::NumericType;
use crate::data::DataRow;
use crate::neuron::NeuronMathOperations;
use crate::neuron::GeneralNeuron;

pub struct ConfusionMatrix {
	t_p: u64,
	t_n: u64,
	f_p: u64,
	f_n: u64,
}

impl ConfusionMatrix {
	pub fn new<T: NumericType, M: NeuronMathOperations<T>>(neuron: &GeneralNeuron<T, M>, dataset: &[DataRow<T, bool>], threshold: T) -> Self {
		let mut matrix = Self {
			t_p: 0, t_n: 0, f_p: 0, f_n: 0
		};
		matrix.eval(neuron, dataset, threshold);
		return matrix;
	}

	pub fn eval<T: NumericType, M: NeuronMathOperations<T>>(&mut self, neuron: &GeneralNeuron<T, M>, dataset: &[DataRow<T, bool>], threshold: T) {
		for row in dataset.iter() {
			let prediction = neuron.classify(&row.parameters, threshold);
			match (prediction, row.result) {
				(true, true) => self.t_p += 1,
				(false, false) => self.t_n += 1,
				(false, true) => self.f_n += 1,
				(true, false) => self.f_p += 1,
			}
		}
	}

	pub fn accuracy(&self) -> f64 {
		return (self.t_p + self.t_n) as f64 / (self.t_p + self.t_n + self.f_p + self.f_n) as f64;
	}

	pub fn balanced_accuracy(&self) -> f64 {
		return (self.recall() + self.specifity()) / 2.0;
	}

	pub fn precision(&self) -> f64 {
		if (self.t_p + self.f_p) == 0 {
			return f64::NAN;
		}
		return self.t_p as f64 / (self.t_p + self.f_p) as f64;
	}

	pub fn false_positive_rate(&self) -> f64 {
		return 1.0 - self.specifity();
	}

	pub fn recall(&self) -> f64 {
		return self.t_p as f64 / (self.t_p + self.f_n) as f64;
	}

	pub fn specifity(&self) -> f64 {
		return self.t_n as f64 / (self.t_n + self.f_p) as f64;
	}

	pub fn f1_score(&self) -> f64 {
		let ttp = (2 * self.t_p) as f64;
		return ttp / (ttp + (self.f_n + self.f_p) as f64);
	}

	pub fn roc_rate(&self) -> (f64, f64) {
		return (
			self.f_p as f64 / (self.f_p + self.t_n) as f64,
			self.t_p as f64 / (self.f_n + self.t_p) as f64,
		);
	}
}
