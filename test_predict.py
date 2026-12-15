import sys
import os
sys.path.append(os.path.dirname(__file__))

from predict import predict_intrusion

print('Testing prediction function:')
print('Normal values:', predict_intrusion([0.00001, 0.1, 0.0001, 0.01, 0.05]))
print('Attack values:', predict_intrusion([0.5, 0.9, 0.1, 0.8, 0.9]))
print('Zero values:', predict_intrusion([0.0, 0.0, 0.0, 0.0, 0.0]))