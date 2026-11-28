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

	pub fn transform(&self, inputs: &mut [T]) {
		assert_eq!(inputs.len(), self.means.len());

		for ((input, mean), standard) in inputs.iter_mut()
			.zip(&self.means)
			.zip(&self.standards)
		{
			*input = (*input - *mean) / *standard;
		}
	}
}
