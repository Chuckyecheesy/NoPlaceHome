"""
AWS SageMaker Endpoint Client for Shelter Occupancy Forecasting

This module provides utilities to connect to and invoke an AWS SageMaker endpoint
for shelter occupancy predictions.
"""

import json
import boto3
from typing import Dict, List, Any, Union
import pandas as pd
import numpy as np


class SageMakerEndpointClient:
    """Client for invoking AWS SageMaker endpoints."""
    
    def __init__(self, endpoint_name: str, region_name: str = 'us-east-1'):
        """
        Initialize SageMaker endpoint client.
        
        Args:
            endpoint_name: Name of the deployed SageMaker endpoint
            region_name: AWS region (default: us-east-1)
        """
        self.endpoint_name = endpoint_name
        self.region_name = region_name
        self.client = boto3.client('sagemaker-runtime', region_name=region_name)
    
    def invoke_endpoint(
        self,
        payload: Union[str, bytes, Dict],
        content_type: str = 'application/json'
    ) -> Dict[str, Any]:
        """
        Invoke the SageMaker endpoint with the given payload.
        
        Args:
            payload: Input data (dict will be converted to JSON)
            content_type: MIME type of the payload (default: application/json)
        
        Returns:
            Response body parsed as JSON
        """
        # Convert dict to JSON if needed
        if isinstance(payload, dict):
            body = json.dumps(payload)
        elif isinstance(payload, bytes):
            body = payload
        else:
            body = str(payload)
        
        response = self.client.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType=content_type,
            Body=body
        )
        
        # Parse response
        result = json.loads(response['Body'].read().decode())
        return result
    
    def predict_occupancy(
        self,
        features: Union[Dict, pd.DataFrame],
        location: str = None
    ) -> Dict[str, Any]:
        """
        Make occupancy predictions for given features.
        
        Args:
            features: Feature dict or DataFrame row
            location: Optional location identifier for logging
        
        Returns:
            Prediction result with predictions and metadata
        """
        if isinstance(features, pd.DataFrame):
            if len(features) > 1:
                # Batch prediction
                return self.batch_predict_occupancy(features, location)
            features = features.iloc[0].to_dict()
        
        payload = {
            'instances': [features]
        }
        
        result = self.invoke_endpoint(payload)
        
        return {
            'location': location,
            'predictions': result,
            'features_used': features
        }
    
    def batch_predict_occupancy(
        self,
        features_df: pd.DataFrame,
        location: str = None
    ) -> Dict[str, Any]:
        """
        Make batch occupancy predictions.
        
        Args:
            features_df: DataFrame with feature rows
            location: Optional location identifier
        
        Returns:
            Batch prediction results
        """
        instances = features_df.to_dict('records')
        payload = {'instances': instances}
        
        result = self.invoke_endpoint(payload)
        
        return {
            'location': location,
            'n_predictions': len(instances),
            'predictions': result,
            'features_count': len(features_df)
        }
    
    def health_check(self) -> bool:
        """
        Check if the endpoint is healthy and accessible.
        
        Returns:
            True if endpoint is accessible, False otherwise
        """
        try:
            # Invoke with dummy payload to check connectivity
            dummy_payload = {'instances': [{}]}
            self.invoke_endpoint(dummy_payload)
            return True
        except Exception as e:
            print(f"Endpoint health check failed: {str(e)}")
            return False


def create_sagemaker_client(
    endpoint_name: str,
    region_name: str = 'us-east-1'
) -> SageMakerEndpointClient:
    """
    Factory function to create a SageMaker endpoint client.
    
    Args:
        endpoint_name: Name of the deployed endpoint
        region_name: AWS region
    
    Returns:
        Configured SageMakerEndpointClient instance
    """
    return SageMakerEndpointClient(endpoint_name, region_name)


# Example usage:
if __name__ == "__main__":
    # Initialize client with your endpoint details
    endpoint_name = "shelter-occupancy-forecast"
    region = "us-east-1"
    
    client = create_sagemaker_client(endpoint_name, region)
    
    # Check health
    if client.health_check():
        print(f"✓ Connected to endpoint: {endpoint_name}")
    else:
        print(f"✗ Failed to connect to endpoint: {endpoint_name}")
