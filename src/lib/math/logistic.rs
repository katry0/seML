use crate::{FloatType};
use crate::neuron::{GeneralNeuron, NeuronMathOperations};


pub struct LogisticMathOperations;

impl LogisticMathOperations {
	fn sigmoid<T: FloatType>(value: T) -> T {
		if value > T::ZERO {
			return T::ONE / (T::ONE + (-value).exp());
		}
		else {
			let exp = value.exp();
			return exp / (T::ONE + exp);
		}
	}
}

impl<T: FloatType> NeuronMathOperations<T> for LogisticMathOperations {
	type Result = bool;

	fn predict(&self, neuron: &GeneralNeuron<T, Self>, inputs: &[T]) -> T {
		return Self::sigmoid(neuron.logit(inputs));
	}

	fn loss(&self, neuron: &GeneralNeuron<T, Self>, dataset: &[(Vec<T>, Self::Result)]) -> T {
		let mut error = T::ZERO;
		for (params, result) in dataset.iter() {
			let prediction = neuron.predict(params);
			let result = T::from_u8(*result as u8);
			error -= result * prediction.ln() + (T::ONE - result) * (T::ONE - prediction).ln();
		}
		return error / T::from_usize(dataset.len());
	}

	fn deltas(&self, neuron: &GeneralNeuron<T, Self>, dataset: &[(Vec<T>, Self::Result)]) -> (Vec<T>, T) {
		let mut delta_bias = T::ZERO;
		let mut delta_weights = vec![T::ZERO; dataset[0].0.len()];

		for (parameters, result) in dataset.iter() {
			let error = neuron.predict(parameters) - T::from_u8(*result as u8);
			delta_bias += error;
			for (dw, p) in delta_weights.iter_mut().zip(parameters) {
				*dw += error * *p;
			}
		}

		let data_len = T::from_usize(dataset.len());
		for dw in delta_weights.iter_mut() {
			*dw = *dw / data_len;
		}
		return (
			delta_weights,
			delta_bias / data_len
		);
	}
}
