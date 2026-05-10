# SageMaker Integration Usage Guide

## How to Use the SageMaker Endpoint Client in Your Notebook

### 1. **Import the client into your notebook**

```python
from sagemaker_client import create_sagemaker_client
import json

# Load configuration
with open('sagemaker_config.json', 'r') as f:
    config = json.load(f)

# Create client
client = create_sagemaker_client(
    endpoint_name=config['sagemaker']['endpoint_name'],
    region_name=config['sagemaker']['region_name']
)
```

### 2. **Check endpoint health**

```python
# Verify connection to your endpoint
is_healthy = client.health_check()
print(f"Endpoint healthy: {is_healthy}")
```

### 3. **Single prediction**

```python
# Prepare features (e.g., from your ts_location DataFrame)
sample_features = {
    'OCCUPIED_ROOMS': 45.0,
    'year': 2024,
    'month': 5,
    'day': 9,
    'day_of_week': 3,
    'lag_1': 44.0,
    'lag_7': 42.5,
    'rolling_7': 43.2,
    'rolling_14': 42.8,
    'occupancy_rate_lag_1': 0.85,
    'occupancy_rate_lag_7': 0.84,
    'occupancy_rate_rolling_7': 0.84,
    'occupancy_rate_rolling_14': 0.83
}

# Make prediction
prediction = client.predict_occupancy(
    features=sample_features,
    location="123 Main St, T1A 1A1"
)

print(f"Prediction: {prediction}")
```

### 4. **Batch predictions (multiple locations/dates)**

```python
# Prepare batch of features
batch_features = ts_location[
    ['OCCUPIED_ROOMS', 'year', 'month', 'day', 'day_of_week', 
     'lag_1', 'lag_7', 'rolling_7', 'rolling_14',
     'occupancy_rate_lag_1', 'occupancy_rate_lag_7', 
     'occupancy_rate_rolling_7', 'occupancy_rate_rolling_14']
].head(100)

# Batch predict
batch_result = client.batch_predict_occupancy(
    features_df=batch_features,
    location="All locations"
)

print(f"Made {batch_result['n_predictions']} predictions")
```

### 5. **Custom payload (advanced)**

```python
# For custom payload formats
custom_payload = {
    'instances': [sample_features],
    'configuration': {
        'max_concurrent_transforms': 1
    }
}

result = client.invoke_endpoint(
    payload=custom_payload,
    content_type='application/json'
)

print(result)
```

## Configuration

Edit `sagemaker_config.json` to update:
- `endpoint_name`: Your deployed SageMaker endpoint name
- `region_name`: AWS region where endpoint is deployed
- `batch_size`: Maximum records per batch request
- `timeout_seconds`: Request timeout

## AWS Setup Required

1. Deploy a SageMaker endpoint
2. Configure AWS credentials (via `~/.aws/credentials` or environment variables)
3. Ensure IAM role has `sagemaker:InvokeEndpoint` permission

## Example: End-to-end workflow

```python
from sagemaker_client import create_sagemaker_client
import json

# Load config and create client
with open('sagemaker_config.json', 'r') as f:
    config = json.load(f)

client = create_sagemaker_client(
    config['sagemaker']['endpoint_name'],
    config['sagemaker']['region_name']
)

# Check health
if not client.health_check():
    print("Endpoint not available!")
else:
    # Make predictions on your time-series data
    predictions = []
    for location in ts_location['LOCATION_ADDRESS'].unique():
        loc_data = ts_location[ts_location['LOCATION_ADDRESS'] == location]
        result = client.batch_predict_occupancy(loc_data, location)
        predictions.append(result)
    
    print(f"Generated predictions for {len(predictions)} locations")
```

## Troubleshooting

- **Module not found**: Ensure `sagemaker_client.py` is in the same directory as your notebook
- **AWS credentials error**: Set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_DEFAULT_REGION` environment variables
- **Endpoint not found**: Verify endpoint name and region in `sagemaker_config.json`
- **Invoke error**: Check that the endpoint is in "InService" status in SageMaker console
