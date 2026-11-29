use crate::{NumericType, LogicNumericType};


#[derive(Clone)]
pub struct DataRow<T: NumericType, R: LogicNumericType> {
	pub parameters: Vec<T>,
	pub result: R,
}

pub struct DataSet<T: NumericType, R: LogicNumericType> {
	raw_data: Vec<DataRow<T, R>>,
	train_end: usize,
	validation_end: usize,
}

impl<T: NumericType, R: LogicNumericType> DataSet<T, R> {
	pub fn new(data: Vec<DataRow<T, R>>, distribution: (u8, u8, u8)) -> Self {
		let (train, validation, test) = (
			distribution.0 as usize,
			distribution.1 as usize,
			distribution.2 as usize,
		);
		let total = train + validation + test;
		assert!(total > 0);
		let train_end = data.len() * train / total;
		let validation_end = data.len() * (train + validation) / total;
		Self {
			raw_data: data,
			train_end,
			validation_end,
		}
	}

	pub fn from_tuples(data: Vec<(Vec<T>, R)>, distribution: (u8, u8, u8)) -> Self {
		let data: Vec<DataRow<T, R>> = data.into_iter().map(|(p, r)| {DataRow{parameters: p, result: r}}).collect();
		Self::new(data, distribution)
	}

	pub fn training_data(&self) -> &[DataRow<T, R>] {
		return &self.raw_data[..self.train_end];
	}

	pub fn validation_data(&self) -> &[DataRow<T, R>] {
		return &self.raw_data[self.train_end..self.validation_end];
	}

	pub fn testing_data(&self) -> &[DataRow<T, R>] {
		return &self.raw_data[self.validation_end..];
	}

	pub fn data_mut(&mut self) -> &mut Vec<DataRow<T, R>> {
		return &mut self.raw_data;
	}
}
