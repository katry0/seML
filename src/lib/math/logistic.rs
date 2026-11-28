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
			return T::ONE / (T::ONE + exp);
		}
	}
}

impl<T: FloatType> NeuronMathOperations<T> for LogisticMathOperations {
	type Result = T;

	fn predict(&self, neuron: &GeneralNeuron<T, Self>, inputs: &[T]) -> T {
		return Self::sigmoid(neuron.logit(inputs));
	}

	fn loss(&self, neuron: &GeneralNeuron<T, Self>, dataset: &[(Vec<T>, Self::Result)]) -> T {
		let mut error = T::ZERO;
		for (params, result) in dataset.iter() {
			error += (neuron.predict(params) - *result).powi(2);
		}
		return error;
	}

	fn deltas(&self, neuron: &GeneralNeuron<T, Self>, dataset: &[(Vec<T>, Self::Result)]) -> (Vec<T>, T) {
		let mut delta_bias = T::ZERO;
		let mut delta_weights = vec![T::ZERO; dataset[0].0.len()];

		for (parameters, result) in dataset.iter() {
			let error = neuron.predict(parameters) - *result;
			delta_bias += error;
			for (dw, p) in delta_weights.iter_mut().zip(parameters) {
				*dw += error * *p;
			}
		}

		let data_len = T::from_usize(dataset.len());
		let two = T::from_f64(2.0);

		for dw in delta_weights.iter_mut() {
			*dw = two * *dw / data_len;
		}
		return (
			delta_weights,
			two * delta_bias / data_len
		);
	}
}
