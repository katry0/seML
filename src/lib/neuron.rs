use crate::{LogicNumericType, NumericType, data::DataRow};

pub trait NeuronMathOperations<T: NumericType>: Sized {
	type Result: LogicNumericType;

	fn predict(&self, neuron: &GeneralNeuron<T, Self>, inputs: &[T]) -> T;
	fn loss(&self, neuron: &GeneralNeuron<T, Self>, dataset: &[DataRow<T, Self::Result>]) -> T;
	fn deltas(&self,neuron: &GeneralNeuron<T, Self>, dataset: &[DataRow<T, Self::Result>]) -> (Vec<T>, T);
}

pub struct GeneralNeuron<T: NumericType, M: NeuronMathOperations<T>> {
	weights: Vec<T>,
	bias: T,
	math: M,
}

impl<T: NumericType, M: NeuronMathOperations<T>> GeneralNeuron<T, M> {
	pub fn new(weights: Option<Vec<T>>, bias: Option<T>, math: M) -> Self {
		Self {
			weights: weights.unwrap_or_default(),
			bias: bias.unwrap_or(T::ZERO),
			math,
		}
	}

	pub fn weights(&self) -> &[T] {
		return &self.weights;
	}

	pub fn bias(&self) -> T {
		return self.bias;
	}

	pub fn logit(&self, inputs: &[T]) -> T {
		assert_eq!(inputs.len(), self.weights.len());
		let mut prediction = self.bias;
		for (input, weight) in inputs.iter().zip(&self.weights) {
			prediction += *input * *weight;
		}
		return prediction;
	}

	pub fn predict(&self, inputs: &[T]) -> T {
		assert_eq!(inputs.len(), self.weights.len());
		return self.math.predict(self, inputs);
	}

	pub fn classify(&self, inputs: &[T], threshold: T) -> bool {
		return self.predict(inputs) >= threshold;
	}

	pub fn loss(&self, dataset: &[DataRow<T, M::Result>]) -> T {
		return self.math.loss(self, dataset);
	}

	pub fn train(&mut self, dataset: &[DataRow<T, M::Result>], epochs: u64, learning_rate: T) {
		assert!(! dataset.is_empty());
		let params_len = dataset[0].parameters.len();
		if self.weights.len() != params_len {
			self.weights = vec![T::ZERO; params_len];
			self.bias = T::ZERO;
		}
		for _ in 0..epochs {
			let (delta_weights, delta_bias) = self.math.deltas(self, dataset);
			assert_eq!(delta_weights.len(), self.weights.len());
			self.bias -= delta_bias * learning_rate;
			for (weight, delta) in self.weights.iter_mut().zip(delta_weights) {
				*weight -= delta * learning_rate;
			}
		}
	}
}
