use std::ops::Range;
use rand::RngExt;
use seML::{data::DataSet, math::{linear::LinearMathOperations, logistic::LogisticMathOperations}, metric::ConfusionMatrix, neuron::GeneralNeuron, scaler::StandardScaler};

fn generate_random_data_for_linear(parameters: &[f64], bias: f64, count: usize, ranges: Option<&[Range<f64>]>, noise: Option<Range<f64>>) -> Vec<(Vec<f64>, f64)> {
	if let Some(ranges) = ranges {
		assert_eq!(parameters.len(), ranges.len());
	}
	let mut random = rand::rng();
	let mut data = Vec::with_capacity(count);
	let noise = noise.unwrap_or(0.0..0.0);

	for _ in 0..count {
		let mut values = Vec::with_capacity(parameters.len());
		for (i, _) in parameters.iter().enumerate() {
			let rv = if let Some(r) = ranges {
				random.random_range(r[i].clone())
			} else {
				random.random_range(-100.0..100.0)
			};
			values.push(rv);
		}
		let y = values.iter().zip(parameters).map(|(x, weight)| x * weight).sum::<f64>() + bias + random.random_range(noise.clone());
		data.push((values, y));
	}
	return data;
}

fn run(dataset: &DataSet<f64, f64>, scaler: &StandardScaler<f64>, epochs: u64, patience: u64, min_delta: f64, learning_rate: f64, l1: f64, l2: f64) {
	let mut neuron = GeneralNeuron::new(None, None, LinearMathOperations);
	neuron.train(dataset.training_data(), dataset.validation_data(), epochs, patience, min_delta, learning_rate, l1, l2);

	let (w, b) = scaler.original_neuron(neuron.weights(), neuron.bias());
	println!("{} epochs and {} learning rate and {} {} lambdas", epochs, learning_rate, l1, l2);
	println!("patience: {}, min_delta: {}", patience, min_delta);
	println!("weights: {:?}", w);
	println!("bias: {}", b);
	println!("regulation loss: {}", neuron.loss_reg(l1, l2));
	println!("data loss (training): {}", neuron.loss_data(dataset.training_data()));
	println!("data loss (validation): {}", neuron.loss_data(dataset.validation_data()));
	println!("loss (training): {}", neuron.loss(dataset.training_data(), l1, l2));
	println!("loss (validation): {}", neuron.loss(dataset.validation_data(), l1, l2));
	println!(
    "L2 norm: {}",
    neuron.weights().iter().map(|w| w.powi(2)).sum::<f64>().sqrt()
	);
	println!("\n");
}

fn main() {
	let mut params = vec![3.0, -2.0, 5.0];
	let mut ranges = vec![-1.0..1.0; 3];
	params.extend(vec![0.0; 80]);
	ranges.extend(vec![-1.0..1.0; 80]);
	let raw_dataset = generate_random_data_for_linear(&params, 7.0, 1000, Some(&ranges), Some(-1.0..1.0));
	let raw_dataset_3 = raw_dataset
    .iter()
    .map(|(params, y)| (params[..3].to_vec(), *y))
    .collect::<Vec<_>>();

	let mut dataset = DataSet::from_tuples(raw_dataset, (5, 45, 50));
	let scaler = StandardScaler::new(dataset.training_data());
	scaler.transform_data(dataset.data_mut());

	println!("Model with 83 params (80 fake):");
	// run(&dataset, &scaler, 1, 0.05, 0.0, 0.0);
	// run(&dataset, &scaler, 5, 0.05, 0.0, 0.0);
	// run(&dataset, &scaler, 10, 0.05, 0.0, 0.0);
	// run(&dataset, &scaler, 25, 0.05, 0.0, 0.0);
	// run(&dataset, &scaler, 50, 0.05, 0.0, 0.0);
	// run(&dataset, &scaler, 100, 0.05, 0.0, 0.0);
	// run(&dataset, &scaler, 250, 0.05, 0.0, 0.0);
	// run(&dataset, &scaler, 500, 0.05, 0.0, 0.0);
	run(&dataset, &scaler, 1000, 0, 0.01, 0.05, 0.0, 0.0);
	run(&dataset, &scaler, 1000, 30, 0.01, 0.05, 0.0, 0.0);
	run(&dataset, &scaler, 1000, 0, 0.00, 0.05, 0.1, 0.1);
	run(&dataset, &scaler, 1000, 30, 0.01, 0.05, 0.1, 0.1);


	// run(&dataset, &scaler, 1000, 0.05, 0.0, 0.1);
	// run(&dataset, &scaler, 1000, 0.05, 0.001, 0.0);
	// run(&dataset, &scaler, 1000, 0.05, 0.01, 0.0);
	// run(&dataset, &scaler, 1000, 0.05, 1.0, 0.0);
	// run(&dataset, &scaler, 1000, 0.05, 0.1, 0.1);
//
// 	let mut dataset = DataSet::from_tuples(raw_dataset_3, (5, 45, 50));
// 	let scaler = StandardScaler::new(dataset.training_data());
// 	scaler.transform_data(dataset.data_mut());
//
// 	println!("Model with 3 params:");
// 	run(&dataset, &scaler, 1000, 0, 0.0, 0.05, 0.1, 0.1);
}

//
// fn generate_random_data_for_sigmoid(parameters: &[f64], bias: f64, count: usize, ranges: Option<&[Range<f64>]>) -> Vec<(Vec<f64>, bool)> {
// 	if let Some(ranges) = ranges {
// 		assert_eq!(parameters.len(), ranges.len());
// 	}
// 	let mut random = rand::rng();
// 	let mut data = Vec::with_capacity(count);
//
// 	for _ in 0..count {
// 		let mut values = Vec::with_capacity(parameters.len());
// 		for (i, _) in parameters.iter().enumerate() {
// 			let rv = if let Some(r) = ranges {
// 				random.random_range(r[i].clone())
// 			} else {
// 				random.random_range(-100.0..100.0)
// 			};
// 			values.push(rv);
// 		}
// 		let z = values.iter().zip(parameters).map(|(x, weight)| x * weight).sum::<f64>() + bias;
// 		let y = random.random::<f64>() < LogisticMathOperations::sigmoid(z);
// 		data.push((values, y));
// 	}
// 	return data;
// }
//
// fn run(dataset: &DataSet<f64, bool>, scaler: &StandardScaler<f64>, epochs: u64, learning_rate: f64) {
// 	let mut neuron = GeneralNeuron::new(None, None, LogisticMathOperations);
// 	neuron.train(dataset.training_data(), epochs, learning_rate);
//
// 	println!("Results for {} epochs and {} learning rate", epochs, learning_rate);
// 	println!("weights: {:?}", neuron.weights());
// 	println!("bias: {}", neuron.bias());
//
// 	let (w, b) = scaler.original_neuron(neuron.weights(), neuron.bias());
// 	println!("original weights: {:?}", w);
// 	println!("original bias: {}\n\n", b);
// 	println!("training loss: {}", neuron.loss(dataset.training_data()));
// 	println!("validation loss: {}", neuron.loss(dataset.validation_data()));
// 	println!("testing loss: {}\n\n\n", neuron.loss(dataset.testing_data()));
//
// 	let thresholds = [0.1, 0.3, 0.5, 0.7, 0.9];
//
// 	println!("Threshold | Accuracy | Balanced Accuracy | Precision | Recall | F1 Score | ROC AUC");
// 	let mut best: Option<ConfusionMatrix> = None;
// 	let mut best_t: Option<f64> = None;
// 	for t in thresholds.iter() {
// 		let cm = ConfusionMatrix::new(&neuron, dataset.validation_data(), *t);
// 		if best.is_none() || best.as_ref().unwrap().f1_score() < cm.f1_score() {
// 			best = Some(cm);
// 			best_t = Some(*t);
// 		}
// 	}
// 	let best_t = best_t.unwrap();
// 	let best = ConfusionMatrix::new(&neuron, dataset.testing_data(), best_t);
// 	println!(
// 		"{} | {} | {} | {} | {} | {} | {}",
// 		best_t,
// 		best.accuracy(),
// 		best.balanced_accuracy(),
// 		best.precision(),
// 		best.recall(),
// 		best.f1_score(),
// 		ConfusionMatrix::roc_auc(&neuron, dataset.testing_data()),
// 	);
// }
//
// fn main() {
// 	let raw_dataset = generate_random_data_for_sigmoid(&vec![0.5, -0.03, 5.0], 1.0, 10_000, Some(&vec![-5.0..5.0, -100.0..100.0, -0.1..0.1]));
// 	let mut dataset = DataSet::from_tuples(raw_dataset, (70, 15, 15));
// 	let scaler = StandardScaler::new(dataset.training_data());
// 	scaler.transform_data(dataset.data_mut());
//
// 	run(&dataset, &scaler, 10_000, 0.1);
//
// }
