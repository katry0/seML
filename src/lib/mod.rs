pub mod data;
pub mod math;
pub mod metric;
pub mod neuron;
pub mod scaler;

use std::cmp::Ordering;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};


pub trait LogicNumericType: Copy {
	const ZERO: Self;
	const ONE: Self;
}

pub trait NumericType:
	LogicNumericType
	+ AddAssign<Self> + Add<Self, Output = Self>
	+ DivAssign<Self> + Div<Self, Output = Self>
	+ SubAssign<Self> + Sub<Self, Output = Self>
	+ MulAssign<Self> + Mul<Self, Output = Self>
	+ PartialOrd + Sum + Neg<Output = Self>
	{
		fn from_u8(value: u8) -> Self;
		fn from_f64(value: f64) -> Self;
		fn from_usize(value: usize) -> Self;
		fn cmp(&self, v: Self) -> Ordering;
		fn abs(&self) -> Self;
	}

macro_rules! impl_numeric {
	($($t:ty),* $(,)?) => {
		$(
			impl LogicNumericType for $t {
				const ZERO: Self = 0 as Self;
				const ONE: Self = 1 as Self;
			}
			impl NumericType for $t {
				fn abs(&self) -> Self {
				}
				fn from_f64(value: f64) -> Self {
					return value as Self;
				}
				fn from_usize(value: usize) -> Self {
					value as Self
				}
				fn from_u8(value: u8) -> Self {
					value as Self
				}
				fn cmp(&self, v: Self) -> Ordering {
					match self.partial_cmp(&v) {
						Some(order) => order,
						None => match (self != self, v != v) {
							(true, true) => Ordering::Equal,
							(true, false) => Ordering::Greater,
							(false, true) => Ordering::Less,
							(false, false) => unreachable!(),
						},
					}
				}
			}
		)*
	};
}
impl_numeric!(
	i8, i16, i32, i64, i128, isize,
	u8, u16, u32, u64, u128, usize,
	f32, f64,
);

impl LogicNumericType for bool {
	const ZERO: Self = false;
	const ONE: Self = true;
}

pub trait FloatType:
	NumericType + Neg<Output = Self>
{
	fn sqrt(self) -> Self;
	fn powi(self, exponent: i32) -> Self;
	fn exp(self) -> Self;
	fn ln(self) -> Self;
}

impl FloatType for f32 {
	fn sqrt(self) -> Self {
		f32::sqrt(self)
	}

	fn powi(self, exponent: i32) -> Self {
		f32::powi(self, exponent)
	}

	fn exp(self) -> Self {
		f32::exp(self)
	}

	fn ln(self) -> Self {
		f32::ln(self)
	}
}

impl FloatType for f64 {
	fn sqrt(self) -> Self {
		f64::sqrt(self)
	}

	fn powi(self, exponent: i32) -> Self {
		f64::powi(self, exponent)
	}

	fn exp(self) -> Self {
		f64::exp(self)
	}

	fn ln(self) -> Self {
		f64::ln(self)
	}
}
