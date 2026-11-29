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

	pub fn loss(&self, dataset: &[DataRow<T, M::Result>], lambda_l1: T, lambda_l2: T) -> T {
		return self.loss_data(dataset) + self.loss_reg(lambda_l1, lambda_l2);
	}

	pub fn loss_data(&self, dataset: &[DataRow<T, M::Result>]) -> T {
		return self.math.loss(self, dataset);
	}

	pub fn loss_reg(&self, lambda_l1: T, lambda_l2: T) -> T {
		return {
			lambda_l2 / T::from_f64(2.0) * self.weights.iter().map(|w| * w* *w).sum()
			+ lambda_l1 * self.weights.iter().map(|w| {
				if *w > T::ZERO {*w}
				else {T::ZERO - *w}
			}).sum()
		};
	}

	pub fn delta_reg(&self, lambda_l1: T, lambda_l2: T) -> Vec<T> {
		let mut deltas = Vec::with_capacity(self.weights.len());
		for w in self.weights.iter() {
			deltas.push(lambda_l2 * *w + if *w == T::ZERO {T::ZERO} else if *w > T::ZERO {lambda_l1} else {T::ZERO - lambda_l1});
		}
		return deltas;
	}

	pub fn train(&mut self, train_dataset: &[DataRow<T, M::Result>], validation_dataset: &[DataRow<T, M::Result>], epochs: u64, patience: u64, min_delta: T, learning_rate: T, lambda_l1: T, lambda_l2: T) {
		assert!(! train_dataset.is_empty());
		assert!(! validation_dataset.is_empty());
		let params_len = train_dataset[0].parameters.len();
		if self.weights.len() != params_len {
			self.weights = vec![T::ZERO; params_len];
			self.bias = T::ZERO;
		}

		let mut best = None;
		let mut best_bias = T::ZERO;
		let mut lowest_loss = T::ZERO;
		let mut reference_loss = T::ZERO;
		let mut since_improvement = 0;

		for epoch in 0..epochs {
			let (delta_weights, delta_bias) = self.math.deltas(self, train_dataset);
			let delta_regulariztions = self.delta_reg(lambda_l1, lambda_l2);
			assert_eq!(delta_weights.len(), self.weights.len());
			self.bias -= delta_bias * learning_rate;
			for ((weight, dw), dr) in self.weights.iter_mut().zip(delta_weights).zip(delta_regulariztions) {
				*weight -= (dw + dr) * learning_rate;
			}

			let loss = self.loss_data(validation_dataset);
			if best.is_none() {
				best = Some(self.weights.clone());
				best_bias = self.bias;
				lowest_loss = loss;
				reference_loss = loss;
			}
			else if lowest_loss > loss {
				if reference_loss	 > loss + min_delta {
					since_improvement = 0;
					reference_loss = loss;
				}
				else { since_improvement += 1 }
				best = Some(self.weights.clone());
				best_bias = self.bias;
				lowest_loss = loss;
			}
			else if patience > 0 {
				since_improvement += 1;
				if since_improvement >= patience {
					println!("Early stopping after {} epochs with loss: {}", epoch+1, lowest_loss);
					break;
				}
			}
		}
		if self.loss_data(validation_dataset) > lowest_loss {
			self.weights = best.clone().unwrap();
			self.bias = best_bias;
		}
	}
}
