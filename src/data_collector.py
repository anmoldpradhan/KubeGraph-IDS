#!/usr/bin/env python3
"""
Comprehensive Data Collector for GNN-based Threat Detection
Implements Three Pillars: Logs, Metrics, Traces

Based on supervisor guidance and research objectives from proposal Section 5.2
"""

import json
import time
import requests
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any
from loguru import logger
from dataclasses import dataclass, asdict
import pandas as pd

@dataclass
class ObservabilitySnapshot:
    """Complete observability data snapshot"""
    timestamp: str
    logs: Dict[str, Any]
    metrics: Dict[str, Any]
    traces: Dict[str, Any]
    alerts: List[Dict[str, Any]]
    metadata: Dict[str, str]

class ObservabilityCollector:
    """
    Collects all three pillars of observability for GNN training
    """
    
    def __init__(self, output_dir: str = "./data/observability"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Service endpoints
        self.prometheus_url = "http://localhost:9090"
        self.elasticsearch_url = "http://localhost:9200"
        self.jaeger_url = "http://localhost:16686"
        self.alertmanager_url = "http://localhost:9093"
        
        # Setup logging
        logger.add(
            "logs/data_collection.log",
            rotation="100 MB",
            retention="30 days",
            level="INFO"
        )
        
        logger.info("Observability Collector initialized")
    
    # ==========================================
    # PILLAR 1: METRICS COLLECTION
    # ==========================================
    
    def collect_metrics(self) -> Dict[str, Any]:
        """
        Collect metrics from Prometheus
        Focus: System health, resource usage, network activity
        """
        logger.info("Collecting metrics from Prometheus...")
        
        metrics_data = {
            'collection_time': datetime.now().isoformat(),
            'node_metrics': self._query_node_metrics(),
            'container_metrics': self._query_container_metrics(),
            'network_metrics': self._query_network_metrics(),
            'kubernetes_metrics': self._query_kubernetes_metrics()
        }
        
        return metrics_data
    
    def _query_node_metrics(self) -> List[Dict]:
        """Query node-level metrics"""
        queries = {
            'cpu_usage': '100 - (avg by(instance) (rate(node_cpu_seconds_total{mode="idle"}[5m])) * 100)',
            'memory_usage': '(node_memory_MemTotal_bytes - node_memory_MemAvailable_bytes) / node_memory_MemTotal_bytes * 100',
            'disk_usage': '(node_filesystem_size_bytes - node_filesystem_avail_bytes) / node_filesystem_size_bytes * 100',
            'network_rx': 'rate(node_network_receive_bytes_total[5m])',
            'network_tx': 'rate(node_network_transmit_bytes_total[5m])'
        }
        
        results = []
        for metric_name, query in queries.items():
            try:
                response = requests.get(
                    f"{self.prometheus_url}/api/v1/query",
                    params={'query': query},
                    timeout=10
                )
                if response.status_code == 200:
                    data = response.json()
                    results.append({
                        'metric': metric_name,
                        'values': data.get('data', {}).get('result', [])
                    })
            except Exception as e:
                logger.error(f"Error querying {metric_name}: {e}")
        
        return results
    
    def _query_container_metrics(self) -> List[Dict]:
        """Query container-specific metrics"""
        queries = {
            'container_cpu': 'rate(container_cpu_usage_seconds_total{container!=""}[5m])',
            'container_memory': 'container_memory_usage_bytes{container!=""}',
            'container_network_rx': 'rate(container_network_receive_bytes_total{container!=""}[5m])',
            'container_network_tx': 'rate(container_network_transmit_bytes_total{container!=""}[5m])',
            'container_restarts': 'kube_pod_container_status_restarts_total'
        }
        
        results = []
        for metric_name, query in queries.items():
            try:
                response = requests.get(
                    f"{self.prometheus_url}/api/v1/query",
                    params={'query': query},
                    timeout=10
                )
                if response.status_code == 200:
                    data = response.json()
                    results.append({
                        'metric': metric_name,
                        'values': data.get('data', {}).get('result', [])
                    })
            except Exception as e:
                logger.error(f"Error querying {metric_name}: {e}")
        
        return results
    
    def _query_network_metrics(self) -> List[Dict]:
        """Query network flow metrics"""
        # Network connections between containers
        query = '''
        sum by (source_pod, destination_pod) (
          rate(container_network_transmit_packets_total[5m])
        )
        '''
        
        try:
            response = requests.get(
                f"{self.prometheus_url}/api/v1/query",
                params={'query': query},
                timeout=10
            )
            if response.status_code == 200:
                return response.json().get('data', {}).get('result', [])
        except Exception as e:
            logger.error(f"Error querying network metrics: {e}")
        
        return []
    
    def _query_kubernetes_metrics(self) -> List[Dict]:
        """Query Kubernetes-specific metrics"""
        queries = {
            'pod_status': 'kube_pod_status_phase',
            'deployment_replicas': 'kube_deployment_status_replicas',
            'node_status': 'kube_node_status_condition',
            'service_endpoints': 'kube_service_spec_type'
        }
        
        results = []
        for metric_name, query in queries.items():
            try:
                response = requests.get(
                    f"{self.prometheus_url}/api/v1/query",
                    params={'query': query},
                    timeout=10
                )
                if response.status_code == 200:
                    data = response.json()
                    results.append({
                        'metric': metric_name,
                        'values': data.get('data', {}).get('result', [])
                    })
            except Exception as e:
                logger.error(f"Error querying {metric_name}: {e}")
        
        return results
    
    # ==========================================
    # PILLAR 2: LOGS COLLECTION
    # ==========================================
    
    def collect_logs(self, lookback_minutes: int = 5) -> Dict[str, Any]:
        """
        Collect logs from Elasticsearch
        Focus: System events, security alerts, application logs
        """
        logger.info("Collecting logs from Elasticsearch...")
        
        # Time range for logs
        now = datetime.now()
        start_time = (now - timedelta(minutes=lookback_minutes)).isoformat()
        end_time = now.isoformat()
        
        logs_data = {
            'collection_time': now.isoformat(),
            'time_range': {'start': start_time, 'end': end_time},
            'system_logs': self._query_system_logs(start_time, end_time),
            'container_logs': self._query_container_logs(start_time, end_time),
            'security_logs': self._query_security_logs(start_time, end_time),
            'audit_logs': self._query_audit_logs(start_time, end_time)
        }
        
        return logs_data
    
    def _query_system_logs(self, start_time: str, end_time: str) -> List[Dict]:
        """Query system-level logs"""
        query = {
            "query": {
                "bool": {
                    "must": [
                        {"range": {"@timestamp": {"gte": start_time, "lte": end_time}}},
                        {"term": {"fields.log_type": "system"}}
                    ]
                }
            },
            "size": 1000,
            "sort": [{"@timestamp": "desc"}]
        }
        
        return self._elasticsearch_query("k8s-logs-*", query)
    
    def _query_container_logs(self, start_time: str, end_time: str) -> List[Dict]:
        """Query container-specific logs"""
        query = {
            "query": {
                "bool": {
                    "must": [
                        {"range": {"@timestamp": {"gte": start_time, "lte": end_time}}},
                        {"term": {"fields.log_type": "container"}}
                    ]
                }
            },
            "size": 1000,
            "sort": [{"@timestamp": "desc"}]
        }
        
        return self._elasticsearch_query("k8s-logs-*", query)
    
    def _query_security_logs(self, start_time: str, end_time: str) -> List[Dict]:
        """Query security-related logs (Falco alerts)"""
        # Falco logs containing security events
        query = {
            "query": {
                "bool": {
                    "must": [
                        {"range": {"@timestamp": {"gte": start_time, "lte": end_time}}},
                        {"match": {"message": "falco"}}
                    ]
                }
            },
            "size": 1000,
            "sort": [{"@timestamp": "desc"}]
        }
        
        return self._elasticsearch_query("k8s-logs-*", query)
    
    def _query_audit_logs(self, start_time: str, end_time: str) -> List[Dict]:
        """Query Linux audit logs"""
        # Audit logs for privilege escalation, file access, etc.
        query = {
            "query": {
                "bool": {
                    "must": [
                        {"range": {"@timestamp": {"gte": start_time, "lte": end_time}}},
                        {"exists": {"field": "auditd"}}
                    ]
                }
            },
            "size": 1000,
            "sort": [{"@timestamp": "desc"}]
        }
        
        return self._elasticsearch_query("k8s-logs-*", query)
    
    def _elasticsearch_query(self, index: str, query: Dict) -> List[Dict]:
        """Execute Elasticsearch query"""
        try:
            response = requests.post(
                f"{self.elasticsearch_url}/{index}/_search",
                json=query,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            if response.status_code == 200:
                hits = response.json().get('hits', {}).get('hits', [])
                return [hit['_source'] for hit in hits]
        except requests.exceptions.ConnectionError:
            logger.warning(f"Elasticsearch not available at {self.elasticsearch_url}")
        except Exception as e:
            logger.warning(f"Elasticsearch query error: {e}")
        
        return []
    
    # ==========================================
    # PILLAR 3: TRACES COLLECTION
    # ==========================================
    
    def collect_traces(self, lookback_minutes: int = 5) -> Dict[str, Any]:
        """
        Collect distributed traces from Jaeger
        Focus: Service-to-service communication, request flows
        """
        logger.info("Collecting traces from Jaeger...")
        
        # Get list of services
        services = self._get_jaeger_services()
        
        traces_data = {
            'collection_time': datetime.now().isoformat(),
            'services': services if services else [],
            'traces': [],
            'available': len(services) > 0 if services else False
        }
        
        # Only collect traces if Jaeger is available
        if not services:
            logger.warning("Jaeger not available - skipping trace collection")
            return traces_data
        
        # Collect traces for each service
        for service in services[:10]:  # Limit to 10 services
            traces = self._get_service_traces(service, lookback_minutes)
            if traces:
                traces_data['traces'].extend(traces)
        
        return traces_data
    
    def _get_jaeger_services(self) -> List[str]:
        """Get list of traced services"""
        try:
            response = requests.get(
                f"{self.jaeger_url}/api/services",
                timeout=10
            )
            if response.status_code == 200:
                data = response.json().get('data', [])
                return data if data else []
        except Exception as e:
            logger.warning(f"Jaeger not available (expected if not installed): {e}")
        
        return []
    
    def _get_service_traces(self, service: str, lookback_minutes: int) -> List[Dict]:
        """Get traces for a specific service"""
        lookback_microseconds = lookback_minutes * 60 * 1000000
        
        try:
            response = requests.get(
                f"{self.jaeger_url}/api/traces",
                params={
                    'service': service,
                    'lookback': f'{lookback_microseconds}us',
                    'limit': 100
                },
                timeout=30
            )
            if response.status_code == 200:
                return response.json().get('data', [])
        except Exception as e:
            logger.error(f"Error getting traces for {service}: {e}")
        
        return []
    
    # ==========================================
    # PILLAR 4: ALERTS COLLECTION (Bonus)
    # ==========================================
    
    def collect_alerts(self) -> List[Dict[str, Any]]:
        """
        Collect active alerts from Alertmanager
        Focus: Security anomalies, resource issues
        """
        logger.info("Collecting alerts from Alertmanager...")
        
        try:
            response = requests.get(
                f"{self.alertmanager_url}/api/v2/alerts",
                timeout=10
            )
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            logger.error(f"Error collecting alerts: {e}")
        
        return []
    
    # ==========================================
    # UNIFIED COLLECTION & STORAGE
    # ==========================================
    
    def collect_complete_snapshot(self) -> ObservabilitySnapshot:
        """
        Collect complete observability snapshot
        This is what feeds into your GNN model
        """
        logger.info("=" * 50)
        logger.info("Starting complete observability snapshot collection")
        logger.info("=" * 50)
        
        snapshot = ObservabilitySnapshot(
            timestamp=datetime.now().isoformat(),
            logs=self.collect_logs(),
            metrics=self.collect_metrics(),
            traces=self.collect_traces(),
            alerts=self.collect_alerts(),
            metadata={
                'collector_version': '1.0.0',
                'cluster': 'research-k8s',
                'purpose': 'gnn-threat-detection'
            }
        )
        
        logger.info("Snapshot collection complete")
        return snapshot
    
    def save_snapshot(self, snapshot: ObservabilitySnapshot):
        """Save snapshot to disk"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"observability_snapshot_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(asdict(snapshot), f, indent=2, default=str)
        
        logger.info(f"Snapshot saved: {filename}")
        
        # Also save as CSV for easy analysis
        self._export_to_csv(snapshot, timestamp)
    
    def _export_to_csv(self, snapshot: ObservabilitySnapshot, timestamp: str):
        """Export key metrics to CSV for pandas analysis"""
        csv_dir = self.output_dir / "csv"
        csv_dir.mkdir(exist_ok=True)
        
        # Export metrics
        if snapshot.metrics.get('node_metrics'):
            df_metrics = pd.DataFrame(snapshot.metrics['node_metrics'])
            df_metrics.to_csv(csv_dir / f"metrics_{timestamp}.csv", index=False)
        
        # Export logs summary
        if snapshot.logs.get('system_logs'):
            df_logs = pd.DataFrame(snapshot.logs['system_logs'])
            df_logs.to_csv(csv_dir / f"logs_{timestamp}.csv", index=False)
        
        logger.info(f"CSV exports saved to {csv_dir}")
    
    # ==========================================
    # CONTINUOUS COLLECTION
    # ==========================================
    
    def run_continuous_collection(self, interval_seconds: int = 60):
        """
        Run continuous data collection
        Recommended: 60-second intervals for research
        """
        logger.info(f"Starting continuous collection (interval: {interval_seconds}s)")
        
        try:
            while True:
                snapshot = self.collect_complete_snapshot()
                self.save_snapshot(snapshot)
                
                logger.info(f"Next collection in {interval_seconds} seconds...")
                time.sleep(interval_seconds)
                
        except KeyboardInterrupt:
            logger.info("Collection stopped by user")
        except Exception as e:
            logger.error(f"Collection error: {e}")
            raise


if __name__ == "__main__":
    # Initialize collector
    collector = ObservabilityCollector(
        output_dir="./data/observability"
    )
    
    # Run continuous collection
    # Collect every 60 seconds (adjust based on your needs)
    collector.run_continuous_collection(interval_seconds=60)
