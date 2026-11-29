use crate::data::DataRow;
use crate::{LogicNumericType, FloatType};

pub struct StandardScaler<T: FloatType> {
	means: Vec<T>,
	standards: Vec<T>,
}

impl<T: FloatType> StandardScaler<T> {
	pub fn new<R: LogicNumericType>(dataset: &[DataRow<T, R>]) -> Self {
		assert!(! dataset.is_empty());
		let parameters_count = dataset[0].parameters.len();
		let records_count = T::from_usize(dataset.len());
		let mut means = Vec::with_capacity(parameters_count);
		let mut standards = Vec::with_capacity(parameters_count);

		for i in 0..parameters_count {
			let mut mean = T::ZERO;
			for row in dataset.iter() {
				mean += row.parameters[i];
			}
			mean /= records_count;
			means.push(mean);
			let mut sum = T::ZERO;
			for row in dataset.iter() {
				sum += (row.parameters[i] - mean).powi(2);
			}
			let sigma = (sum / records_count).sqrt();
			standards.push(if sigma > T::ZERO {sigma} else {T::ONE})
		}

		Self {
			means,
			standards,
		}
	}

	pub fn transform_row<R: LogicNumericType>(&self, row: &mut DataRow<T, R>) {
		assert_eq!(row.parameters.len(), self.means.len());

		for ((input, mean), standard) in row.parameters.iter_mut()
			.zip(&self.means)
			.zip(&self.standards)
		{
			*input = (*input - *mean) / *standard;
		}
	}

	pub fn transform_data<R: LogicNumericType>(&self, data: &mut [DataRow<T, R>]) {
		for row in data.iter_mut() {
			self.transform_row(row);
		}
	}

	pub fn original_neuron(&self, weights: &[T], bias: T) -> (Vec<T>, T) {
		let mut original_bias = bias;
		let mut original_weights = Vec::with_capacity(weights.len());

		for (i, w) in weights.iter().enumerate() {
			let weight = *w / self.standards[i];
			original_bias -= weight * self.means[i];
			original_weights.push(weight);
		}

		return (original_weights, original_bias);
	}
}
