#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import json
import os
import tempfile
import pytest
from unittest.mock import Mock, MagicMock

from polygraphy.tools.debug.subtool.precision import BaseMarker, BisectMarker, LinearMarker


class TestBaseMarker:
    def test_set_network_extracts_layer_info(self):
        """Test that set_network correctly extracts layer information."""
        # Create a mock network
        mock_network = Mock()
        mock_network.__len__ = Mock(return_value=3)
        
        # Create mock layers
        mock_layers = []
        for i in range(3):
            layer = Mock()
            layer.name = f"layer_{i}"
            layer.type = Mock()
            layer.type.__str__ = Mock(return_value=f"trt.LayerType.CONVOLUTION")
            mock_layers.append(layer)
        
        mock_network.get_layer = Mock(side_effect=lambda idx: mock_layers[idx])
        
        # Create marker and set network
        marker = BaseMarker(max_layers=3, direction="forward", num_layers_to_mark=2)
        marker.set_network(mock_network)
        
        # Verify layer info was extracted
        assert len(marker.layer_info) == 3
        assert marker.layer_info[0]["name"] == "layer_0"
        assert marker.layer_info[0]["index"] == 0
        assert marker.layer_info[0]["type"] == "CONVOLUTION"
    
    def test_success_message_saves_json(self):
        """Test that success_message saves layer information to JSON."""
        # Create a marker with mock layer info
        marker = BaseMarker(max_layers=5, direction="forward", num_layers_to_mark=3)
        marker.good = 3
        marker.layer_info = [
            {"index": i, "name": f"layer_{i}", "type": "CONVOLUTION"}
            for i in range(5)
        ]
        
        # Use a temporary directory for the test
        with tempfile.TemporaryDirectory() as tmpdir:
            original_dir = os.getcwd()
            try:
                os.chdir(tmpdir)
                
                # Call success_message
                marker.success_message()
                
                # Verify JSON file was created
                json_file = "polygraphy_precision_layers.json"
                assert os.path.exists(json_file)
                
                # Verify JSON content
                with open(json_file, "r") as f:
                    data = json.load(f)
                
                assert "summary" in data
                assert "layers" in data
                assert data["summary"]["total_layers_to_mark"] == 3
                assert data["summary"]["direction"] == "forward"
                assert len(data["layers"]) == 3
                assert data["layers"][0]["name"] == "layer_0"
                
            finally:
                os.chdir(original_dir)
    
    def test_select_layers_forward(self):
        """Test layer selection in forward direction."""
        marker = BaseMarker(max_layers=10, direction="forward", num_layers_to_mark=5)
        layers = list(marker.select_layers())
        assert layers == [0, 1, 2, 3, 4]
    
    def test_select_layers_reverse(self):
        """Test layer selection in reverse direction."""
        marker = BaseMarker(max_layers=10, direction="reverse", num_layers_to_mark=5)
        layers = list(marker.select_layers())
        assert layers == [5, 6, 7, 8, 9]


class TestBisectMarker:
    def test_bisect_marker_initialization(self):
        """Test BisectMarker initialization."""
        marker = BisectMarker(max_layers=100, direction="forward")
        assert marker.max_layers == 100
        assert marker.direction == "forward"
        assert marker.num_layers_to_mark == 100
        assert marker.bad == 0
        assert marker.good == 101
    
    def test_bisect_marker_step_success(self):
        """Test BisectMarker step on success."""
        marker = BisectMarker(max_layers=100, direction="forward")
        marker.num_layers_to_mark = 50
        
        # Simulate a successful iteration
        done = marker.step(success=True)
        
        assert marker.good == 50
        assert marker.num_layers_to_mark == 25  # (50 + 0) / 2
        assert not done
    
    def test_bisect_marker_step_failure(self):
        """Test BisectMarker step on failure."""
        marker = BisectMarker(max_layers=100, direction="forward")
        marker.num_layers_to_mark = 50
        
        # Simulate a failed iteration
        done = marker.step(success=False)
        
        assert marker.bad == 50
        assert marker.num_layers_to_mark == 76  # ceil((101 + 50) / 2)
        assert not done


class TestLinearMarker:
    def test_linear_marker_initialization(self):
        """Test LinearMarker initialization."""
        marker = LinearMarker(max_layers=100, direction="forward")
        assert marker.max_layers == 100
        assert marker.direction == "forward"
        assert marker.num_layers_to_mark == 0
        assert marker.good == 101
    
    def test_linear_marker_step_failure(self):
        """Test LinearMarker step on failure."""
        marker = LinearMarker(max_layers=100, direction="forward")
        
        # Simulate a failed iteration
        done = marker.step(success=False)
        
        assert marker.num_layers_to_mark == 1
        assert not done
    
    def test_linear_marker_step_success(self):
        """Test LinearMarker step on success."""
        marker = LinearMarker(max_layers=100, direction="forward")
        marker.num_layers_to_mark = 10
        
        # Simulate a successful iteration
        done = marker.step(success=True)
        
        assert marker.good == 10
        assert done
