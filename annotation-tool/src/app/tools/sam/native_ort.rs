use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use imask::NonZeroRange;
use log::debug;
use ndarray::Array;
use ort::{Error as OrtError, environment::Environment, session::Session, value::Value};

use super::{InferenceError, SamEmbeddings, inference::extract_pixel_ranges};

#[derive(Clone)]
pub struct SamSession {
    encoder: Arc<Mutex<Session>>,
    decoder: Arc<Mutex<Session>>,
}

impl SamSession {
    pub fn new(path: &Path) -> Result<Self, InferenceError> {
        eprintln!("[DEBUG] SamSession::new called with path: {:?}", path);
        eprintln!("[DEBUG] About to create Session::builder()...");
        let environment = environment()?;
        let mut builder = encoder_builder(&environment)?;
        eprintln!("[DEBUG] Session::builder() succeeded");
        let encoder = builder.commit_from_file(path.join("vit_t_encoder.onnx"))?;
        eprintln!("[DEBUG] encoder loaded");
        let decoder =
            Session::builder(&environment)?.commit_from_file(path.join("vit_t_decoder.onnx"))?;
        eprintln!("[DEBUG] decoder loaded");

        Ok(Self {
            encoder: Arc::new(encoder.into()),
            decoder: Arc::new(decoder.into()),
        })
    }

    /// The embeddings of `image` (RGB8, as displayed): runs the encoder,
    /// which takes a while
    pub fn encode(&self, image: image::RgbImage) -> Result<SamEmbeddings, InferenceError> {
        let mut encoder = self.encoder.lock().expect("Mutex is not poisoned");
        let image_input = super::inference::prepare_image_input(image)?;
        // Prepare tensor for the SAM encoder model
        let input_as_values = image_input.image_data.to_owned();
        let encoder_inputs = ort::inputs![Value::from_array(input_as_values)?];

        // Run encoder to get image embeddings
        let outputs = encoder.run(encoder_inputs)?;
        // return Err(InferenceError::Other(Arc::new(std::io::Error::other(
        //     "Testing purpose",
        // ))));
        let embeddings = outputs
            .into_iter()
            .next()
            .ok_or_else(|| InferenceError::UnexpectedOutput("Expected a output".into()))?
            .1
            .try_extract_array::<f32>()
            .map_err(|e| InferenceError::UnexpectedOutput(format!("Expected f32: {e:?}")))?
            .view()
            .t()
            .reversed_axes()
            .into_owned();

        let embeddings = Value::from_array(embeddings)?;
        Ok(image_input.map(|_| embeddings))
    }

    pub fn decode_prompt(
        &self,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        embeddings: &SamEmbeddings,
    ) -> Result<Vec<NonZeroRange<u64>>, InferenceError> {
        // Prepare input for decoder

        // Get embeddings, image sizes and ONNX model instances from Web Application state
        let orig_width = embeddings.original_width.get() as f32;
        let orig_height = embeddings.original_height.get() as f32;
        let resized_width = embeddings.resized_width.get() as f32;
        let resized_height = embeddings.resized_height.get() as f32;
        let mut decoder = self.decoder.lock().expect("Mutex is not poisoned");
        let embeddings_as_values = embeddings.image_data.clone();

        let x_ratio = resized_width / orig_width;
        let y_ratio = resized_height / orig_height;
        let point_coords =
            ndarray::array![[[x1 * x_ratio, y1 * y_ratio], [x2 * x_ratio, y2 * y_ratio]]];

        // Labels
        let point_labels = ndarray::array![[2.0_f32, 3.0_f32]];

        // Encode mask prompt (dummy)
        let mask_input = Array::<f32, _>::zeros((1, 1, 256, 256));
        let has_mask_input = ndarray::array![0.0_f32];

        // Add original image size
        let orig_im_size = ndarray::array![orig_height, orig_width];

        // Prepare inputs for SAM decoder
        let decoder_inputs = ort::inputs![
            embeddings_as_values,
            Value::from_array(point_coords)?,
            Value::from_array(point_labels)?,
            Value::from_array(mask_input)?,
            Value::from_array(has_mask_input)?,
            Value::from_array(orig_im_size)?,
        ];

        // Run the SAM decoder
        let outputs = decoder.run(decoder_inputs)?;
        debug!(
            "Outputs {:?}",
            outputs
                .iter()
                .map(|(_, x)| x.try_extract_array::<f32>().map(|x| x.view().len()))
                .collect::<Vec<_>>()
        );

        // Process and return output mask (replace negative pixel values to 0 and positive to 1)
        let pixels = outputs
            .into_iter()
            .next()
            .ok_or_else(|| InferenceError::UnexpectedOutput("No output".into()))?
            .1;
        let pixels = pixels
            .try_extract_array::<f32>()
            .map_err(|e| InferenceError::UnexpectedOutput(format!("Output of type f32: {e:?}")))?;
        let pixel_view = pixels.view();

        Ok(extract_pixel_ranges(
            pixel_view.iter().copied(),
            embeddings.original_width,
        ))
    }
}

/// The environment of all sessions. ONNX Runtime allows only one per process,
/// building another fails even after the first is dropped.
fn environment() -> Result<Environment, OrtError> {
    static ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);
    let mut environment = ENVIRONMENT.lock().expect("Mutex is not poisoned");
    if let Some(environment) = environment.as_ref() {
        return Ok(environment.clone());
    }
    Ok(environment.insert(ort::init().build()?).clone())
}

/// For the encoder, which runs whenever the display changes: it leaves a
/// core to the UI and doesn't spin while waiting, not to make the UI lag
fn encoder_builder(
    environment: &Environment,
) -> Result<ort::session::builder::SessionBuilder, OrtError> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |cores| cores.get().saturating_sub(1).max(1));
    Ok(Session::builder(environment)?
        .with_intra_threads(threads)?
        .with_intra_op_spinning(false)?
        .with_inter_op_spinning(false)?)
}

impl From<OrtError> for InferenceError {
    fn from(value: OrtError) -> Self {
        InferenceError::Other(Arc::new(value))
    }
}
