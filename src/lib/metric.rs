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

	pub fn reset(&mut self) {
		self.t_p = 0;
		self.t_n = 0;
		self.f_p = 0;
		self.f_n = 0;
	}

	pub fn accuracy(&self) -> f64 {
		return (self.t_p + self.t_n) as f64 / (self.t_p + self.t_n + self.f_p + self.f_n) as f64;
	}

	pub fn balanced_accuracy(&self) -> f64 {
		return (self.recall() + self.specificity()) / 2.0;
	}

	pub fn precision(&self) -> f64 {
		return self.t_p as f64 / (self.t_p + self.f_p) as f64;
	}

	pub fn false_positive_rate(&self) -> f64 {
		return 1.0 - self.specificity();
	}

	pub fn recall(&self) -> f64 {
		return self.t_p as f64 / (self.t_p + self.f_n) as f64;
	}

	pub fn specificity(&self) -> f64 {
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

	pub fn roc_auc<T: NumericType, M: NeuronMathOperations<T>>(neuron: &GeneralNeuron<T, M>, dataset: &[DataRow<T, bool>]) -> f64 {
		let mut positives = Vec::new();
		let mut negatives = Vec::new();
		for row in dataset.iter() {
			if row.result {
				positives.push(neuron.predict(&row.parameters))
			} else { negatives.push(neuron.predict(&row.parameters)) }
		}
		positives.sort_by(|a, b| a.cmp(*b));
		negatives.sort_by(|a, b| a.cmp(*b));
		if positives.is_empty() || negatives.is_empty() { return f64::NAN; }
		let mut np = 0;
		let mut same_values = 1.0;
		let mut score = 0.0;
		for p in positives.iter() {
			while np < negatives.len() && *p > negatives[np] {
				np += 1;
				same_values = 1.0;
			};
			if np < negatives.len() && *p == negatives[np] {
				while np+1 < negatives.len() && negatives[np] == negatives[np+1] {
					np += 1;
					same_values += 1.0;
				}
				score += np as f64 - same_values + 1.0;
				score += same_values * 0.5;
			}
			else {
				score += np as f64
			}
		}
		return score / (positives.len() * negatives.len()) as f64;
	}
}
