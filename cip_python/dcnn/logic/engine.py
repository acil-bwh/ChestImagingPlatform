import os
import logging
import argparse
import datetime
import json
import pickle
import time
import warnings
import math
import numpy as np
import sys
import h5py


import tensorflow as tf
from tensorflow.keras import backend as K, callbacks, optimizers

from cip_python.dcnn.logic.utils import Utils
from cip_python.dcnn.data import H5Manager

class Engine(object):
    '''
    Class that controls the global processes of the CNN (training, validating, testing).
    LEGACY: the training part is a reference for old projects and doesn't run with current versions of TensorFlow.
    '''

    def __init__(self, parameters_dict=None, output_folder=None):
        '''
        Constructor
        Args:
            parameters_dict: dictionary of parameters
            output_folder: all the output files will be created here (log, models, training files, etc.)
        '''
        self.output_folder = output_folder
        if output_folder:
            if not os.path.isdir(self.output_folder):
                os.makedirs(self.output_folder)
            logging.info("Results will be stored in " + self.output_folder)

        self.network = None
        self.parameters_dict = parameters_dict
        self.train_dataset_manager = None


    @property
    def parameters_file_path(self):
        '''
        Path to save the parameters json file
        Returns:
            Path to the file
        '''
        return os.path.join(self.output_folder, 'parameters_dict.json')

    @property
    def model_file_path(self):
        '''
        Path to save the final H5 model
        Returns:
            Path to the file
        '''
        return os.path.join(self.output_folder, 'model.h5')

    @property
    def model_summary_file_path(self):
        '''
        Path to save the Keras model summary
        Returns:
            Path to the file
        '''
        return os.path.join(self.output_folder, "model_summary.txt")

    def save_summary(self, model):
        """
        Save the model Keras summary in a txt file
        :param model:
        """
        f = open(self.model_summary_file_path, 'w')

        def print_fn(s):
            f.write(s + "\n")

        model.summary(print_fn=print_fn)
        f.close()

    def add_environment_info_to_parameters_dict(self, parameters_dict):
        """
        Add git tag, python version, etc., to a dictionary of parameters in the current environment
        :param parameters_dict:
        :return:
        """
        try:
            parameters_dict['python_version'] = str(sys.version)
            parameters_dict['tensorflow_version'] = tf.__version__
            giturl = Utils.get_git_url()
            parameters_dict['git_tag'] = giturl[0]
            parameters_dict['git_tag_is_dirty'] = giturl[1]
        except Exception as ex:
            logging.error(ex)

    def save_parameters_file(self, parameters_dict=None, file_path=None):
        """
        Save dictionary of parameters to a file
        :param parameters_dict: dictionary of parameters. Default: current parameters
        :param file_path: str. Path to the dictionary of parameters. Default: standard parameters file
        """
        if parameters_dict is None:
            parameters_dict = self.parameters_dict
        if file_path is None:
            file_path = self.parameters_file_path
        with open(file_path, 'wb') as f:
            f.write(json.dumps(parameters_dict, indent=4, sort_keys=False).encode())
            logging.info('Parameters saved to {}'.format(file_path))

    def save_parameters_to_model_h5(self, parameters_dict, h5_file_path):
        """
        Save the json representing a dictionary of parameters to the H5 file that contains the Keras model
        :param parameters_dict: dictionary of parameters.
        :param h5_file_path: str. Path to the H5 file
        """
        json_txt = json.dumps(parameters_dict, indent=4, sort_keys=False)
        with h5py.File(h5_file_path, 'r+') as h5:
            h5.attrs['ACIL_parameters'] = json_txt

    def read_parameters_from_model_h5(self, h5_file_path):
        """
        Read a dictionary of parameters saved in a json format inside an H5 model file
        :param h5_file_path: str. Path to the H5 file
        :return: dictionary of parameters or None if they could not be loaded
        """
        with h5py.File(h5_file_path, 'r') as h5:
            if not 'ACIL_parameters' in h5.attrs:
                warnings.warn("The file does not seem to contain any parameters")
                return None
            json_txt = h5.attrs['ACIL_parameters']
        d = json.loads(json_txt)
        return d

    def get_loss_and_additional_metrics(self, metrics_manager, parameters_dict):
        """
        Obtain the loss function and the additional metric functions that are being used.
        Each element can be either a string representing a regular Keras function or a "pointer" to
        a customized metric.

        When the metrics are obtained from a dictionary of parameters, the 'loss' and (optionally) 'metrics' have a value

        In the case of metrics that contain parameters, two different syntaxes are allowed:
            - metric;param1;param2
            - metric,param1=value1,param2=value2
        :return: Tuple with:
            - Loss functions: List of strings (for regular Keras functions) or pointers to custom additional metrics
            - List of strings (for regular Keras functions) or pointers to custom additional metrics
            - Loss weights (optional): List of float for the loss weights (if they have been declared in the params file)
        """

        metric_functions = []
        loss_function = Utils.get_param('loss', parameters_dict)
        # Check if we have a single loss or multiple
        if isinstance(loss_function, list):
            metric_names = loss_function
        else:
            metric_names = [loss_function]
        num_loss_functions = len(metric_names)

        # Check for additional metrics
        if Utils.get_param('metrics', parameters_dict):
            metric_names.extend(Utils.get_param('metrics', parameters_dict))
        for metric_str in metric_names:
            split1 = metric_str.split('(')
            metric_name = split1[0].strip()
            params = None
            if len(split1) > 1:
                # Look for parameters
                params = split1[1].split(')')[0]

            if metrics_manager.contains_metric(metric_name):
                # Custom metric. Parse parameters (if any)
                args = []
                kwargs = {}
                if params:
                    components = params.split(',')
                    for i in range(len(components)):
                        kv = tuple(map(str.strip, components[i].split('=')))
                        if len(kv) == 1:
                            # Positional arg
                            try:
                                args.append(eval(kv[0]))
                            except:
                                args.append(kv[0])
                        else:
                            # Named arg
                            try:
                                kwargs[kv[0].strip()] = eval(kv[1])
                            except:
                                kwargs[kv[0]] = kv[1]
                # Get the "pointer" to the corresponding function
                metric = metrics_manager.get_metric(metric_name, *args, **kwargs)
                metric_functions.append(metric)
            else:
                # Assume this is a regular Keras metric. Save the string
                metric_functions.append(metric_name)

        # The first element/s in the list are the loss functions
        loss_functions = metric_functions[:num_loss_functions]
        additional_metrics = metric_functions[num_loss_functions:]
        if Utils.get_param("loss_weights", parameters_dict):
            loss_weights = Utils.get_param("loss_weights", parameters_dict)
            return loss_functions, additional_metrics, loss_weights
        else:
            # Do not use loss weights
            return loss_functions, additional_metrics


    def get_optimizer(self, parameters_dict):
        """
        Build a Keras optimizer based on a dictionary of parameters
        :param parameters_dict: dictionary of string-string
        """
        optimizer = Utils.get_param('optimizer', parameters_dict)
        assert optimizer is not None, "'optimizer' param is needed"

        with K.name_scope('optimization') as scope:
            return eval('optimizers.' + optimizer)

    def keras_generator(self, ds_manager, network, batch_size, batch_type):
        """
        Iterator to be used in Keras training/testing when there is no data augmentation on the fly
        :param ds_manager: H5DatasetManager object (or any of its child classes)
        :param network: Network object (child class)
        :param batch_size: int. Batch size
        :param batch_type: int. One of the values defined in H5DatasetManager (TRAIN, VALIDATION, TEST)
        :return: data batch for each iteration ready to be used by Keras
        """
        while True:
            # Get the data in the original H5 Dataset format
            xs, ys = ds_manager.get_next_batch(batch_size, batch_type)
            # Adapt to the network structure
            xs, ys = self.format_data_to_network(xs, ys, network)
            yield xs, ys

    def keras_generator_dynamic_augmentation(self, ds_manager, network,
                                             data_augmentor, num_dynamic_augmented_data_per_data_point,
                                             batch_size, batch_type=H5Manager.TRAIN, augment_ys=True):
        """
        Iterator to be used in Keras training/testing when there is data augmentation on the fly
        :param ds_manager: H5DatasetManager object (or any of its child classes)
        :param network: Network object (child class)
        :param data_augmentor: cip_python.dcnn.data.DataAugmentor. Object that will be used to generate augmented data
        :param num_dynamic_augmented_data_per_data_point: int. Number of data points that will be generated on the fly
                                                         for each data point in the dataset
        :param batch_size: int. Total batch size
        :param batch_type: int. One of the values defined in H5DatasetManager (TRAIN, VALIDATION, TEST)
        :return: data batch for each iteration ready to be used by Keras
        """
        # Get the number of original data that will be used for the batch
        num_original_data = math.ceil(batch_size / (num_dynamic_augmented_data_per_data_point  + 1))
        while True:
            # Initialize batch memory
            xs_sizes, ys_sizes = network.get_xs_ys_size()
            num_inputs = len(xs_sizes)
            batch_xs = [np.zeros(((batch_size,) + s), dtype=np.float32) for s in xs_sizes]

            if ys_sizes is not None:
                num_outputs = len(ys_sizes)
                batch_ys = [np.zeros(((batch_size,) + s), dtype=np.float32) for s in ys_sizes]
            else:
                num_outputs = 0
                batch_ys = []

            n = 0
            while n < batch_size:
                # Read all the original data points
                original_xs, original_ys = ds_manager.get_next_batch(num_original_data, batch_type)

                for j in range(num_original_data):
                    xs = [a[j] for a in original_xs]
                    ys = [a[j] for a in original_ys]

                    augmented_xs, augmented_ys = data_augmentor.generate_augmented_data_points(xs, ys,
                                                                                               num_dynamic_augmented_data_per_data_point,
                                                                                               augment_ys=augment_ys)

                    # Insert original data
                    for i in range(num_inputs):
                        batch_xs[i][n] = xs[i]
                    for i in range(num_outputs):
                        batch_ys[i][n] = ys[i]

                    n += 1
                    # Insert augmented data for the current original data point
                    k = 0
                    while k < num_dynamic_augmented_data_per_data_point and n < batch_size:
                        xs = [a[k] for a in augmented_xs]
                        ys = [a[k] for a in augmented_ys]

                        for i in range(num_inputs):
                            batch_xs[i][n] = xs[i]
                        for i in range(num_outputs):
                            batch_ys[i][n] = ys[i]
                        n += 1
                        k += 1
            batch_xs, batch_ys = self.format_data_to_network(batch_xs, batch_ys, network)
            yield batch_xs, batch_ys

    ##########################################################################
    # METHODS THAT SHOULD BE IMPLEMENTED IN CHILD CLASSES
    ##########################################################################
    @classmethod
    def format_data_to_network(cls, xs, ys, network, intensity_checking=False):
        """
        Get a list of inputs/outputs and scale the sizes (if needed) and intensities to the format
        expected by the network.
        :param xs: list of numpy arrays. Network inputs
        :param ys: list of numpy arrays. Network outputs
        :param network: cip_python.dcnn.logic.Network instance. Network to adapt the parameters
        :param intensity_checking: bool. Perform a validation of the intensity levels received (it can be used on predictions)
        :return: None (the method updates the passed data)
        """
        raise NotImplementedError("This method should be implemented in a child class")

    def build_network(self, parameters_dict=None, compile_model=True):
        """
        Build a Network object using a dictionary of parameters (default: self.parameters_dict)
        Generally, it will initialize the self.network variable
        :param parameters_dict: dictionary of parameters to build the network. When specified, it has priority
                                over possible parameters that are stored in the H5
        :param compile_model: bool. Compile the model for training purposes. In this case we will need loss, optimizer, etc.
        :return: Network object
        """
        raise NotImplementedError("This method should be implemented in a child class")

    def train(self):
        """
        Train the network.
        This method has to be implemented by any child classes, but some source code is provided just as a template
        :param use_tensorboard: use Tensorboard to log training
        """
        raise NotImplementedError("This method should be implemented in a child class!")
        start = time.time()
        parameters_dict = self.parameters_dict

        # MODEL
        self.network = NetworkFactory.build_network(parameters_dict, compile_model=True)  # noqa: F821
        self.model = self.network.model
        # Save model
        try:
            with open(self.keras_model_file_path, 'wb') as f:
                model_json = self.model.to_json()
                # Reformat for a more friendly visualization
                parsed = json.loads(model_json)
                f.write(json.dumps(parsed, indent=4).encode())
            logging.info('Keras model saved to {}'.format(self.keras_model_file_path))
        except Exception as ex:
            warnings.warn("The model could not be saved to json: {}".format(ex))

        # DATA
        self.train_dataset_manager = H5Dataset(parameters_dict['train_dataset_path'],  # noqa: F821
                                               network=self.network,
                                               batch_size=parameters_dict['batch_size'],
                                               # Rest of parameters here......
                                               )

        if load_all_data_in_memory:  # noqa: F821
            # Load all the data in memory!
            train_data = self.train_dataset_manager.get_all_train_data()
            validation_data = self.train_dataset_manager.get_all_validation_data()
        else:
            # Load with Keras generators
            # Generate a random partition
            first_test_index = int(parameters_dict['first_test_index'])
            # Partition using cases
            self.train_dataset_manager.generate_train_validation_ixs_random_using_key('cids',
                                                                                      num_data_points_used=first_test_index)
            # Partition using any data
            self.train_dataset_manager.generate_train_validation_ixs_random(num_data_points_used=first_test_index)

            if Utils.get_param("force_steps_per_epoch", parameters_dict):
                # Force the number of steps per epoch
                training_steps_per_epoch = parameters_dict['force_steps_per_epoch']
            else:
                training_steps_per_epoch = self.train_dataset_manager.get_steps_per_epoch_train()

            if self.train_dataset_manager.num_validation_points > 0:
                # The validation dataset is a subset of the train dataset
                validation_data_generator = self.train_dataset_manager.keras_generator_validation()
                m = Utils.get_param('max_validation_steps', parameters_dict)
                if m:
                    validation_steps = m  # In big validation datasets, maybe we want only a subset of the whole dataset
                else:
                    # Analyze the whole validation dataset
                    validation_steps = self.train_dataset_manager.get_steps_validation()
            else:
                # No validation
                validation_data_generator = None
                validation_steps = None

        # CALLBACKS
        my_callbacks = []
        # Add the callback for the rest of the parameters_dict
        if use_tensorboard:  # noqa: F821
            self.tensorBoard_callback = callbacks.TensorBoard(log_dir=self.output_folder, write_graph=True)
            my_callbacks.append(self.tensorBoard_callback)
        else:
            self.tensorBoard_callback = None

        lrmode = Utils.get_param('learning_rate_reduce_mode', parameters_dict)
        loss = "loss" if Utils.get_param("overfit", parameters_dict) else "val_loss"
        if lrmode == 'CONSTANT':
            lr = parameters_dict['initial_learning_rate']
            decay = parameters_dict['learning_rate_reduce_factor']
            warnings.warn("Learning rate scheduler may have changed in recent versions of Keras")
            # We use as epoch the real epoch in the dataset instead of the Keras "artificial" one
            reduce_lr_on_epoch_end_callback = callbacks.LearningRateScheduler(lambda epoch: lr * pow(decay, self.train_dataset_manager.current_epoch))
            my_callbacks.append(reduce_lr_on_epoch_end_callback)
        elif parameters_dict['learning_rate_reduce_mode'] != 'OFF':
            # Reduce learning rate when the validation loss is not reduced
            reduce_lr_on_plateau_callback = callbacks.ReduceLROnPlateau(
                                                monitor=loss,
                                                factor=parameters_dict['learning_rate_reduce_factor'],
                                                patience=parameters_dict['learning_rate_reduce_patience'],
                                                mode=parameters_dict['learning_rate_reduce_mode'],
                                                cooldown=parameters_dict['learning_rate_reduce_cooldown'],
                                                verbose=1)
            my_callbacks.append(reduce_lr_on_plateau_callback)

        if "save_single_model" in parameters_dict and parameters_dict['save_single_model'] == False:
            # Save models every epoch
            p = os.path.join(self.output_folder, '{epoch:02d}.hdf5')
            checkpointer_callback = callbacks.ModelCheckpoint(filepath=p, verbose=0, save_best_only=False,
                                                              save_weights_only=True)
        else:
            # Save only one model
            p = os.path.join(self.output_folder, 'model.hdf5')
            checkpointer_callback = callbacks.ModelCheckpoint(filepath=p, verbose=0, save_best_only=True,
                                                              monitor=loss, save_weights_only=True)

        my_callbacks.append(checkpointer_callback)

        early_stop_patience = Utils.get_param('early_stop_patience', parameters_dict)
        if early_stop_patience:
            early_stopper_callback = callbacks.EarlyStopping(patience=early_stop_patience, monitor=loss)
            my_callbacks.append(early_stopper_callback)

        # Personalized callback
        # callback = GenericCallback(self)
        # my_callbacks.append(callback)

        # Fill dynamic parameters_dict
        giturl = Utils.get_git_url()
        parameters_dict['git_tag'] = giturl[0]
        parameters_dict['git_tag_is_dirty'] = giturl[1]
        parameters_dict['tensorflow_version'] = tf.__version__
        parameters_dict['keras_version'] = tf.keras.__version__

        # Save current parameters_dict to a file
        with open(self.parameters_file_path, 'wb') as f:
            f.write(json.dumps(parameters_dict, indent=4, sort_keys=False).encode())
            logging.info('Parameters saved to {}'.format(self.parameters_file_path))

        # Save the current model summary to a file
        Utils.save_keras_model_summary(self.network.model, self.model_summary_file_path)

        if load_all_data_in_memory:  # noqa: F821
            # Save the parameters_dict to Tensorboard
            summaries = []
            for k, v in parameters_dict.items():
                summaries.append(tf.summary.text(k, tf.convert_to_tensor(str(v))))
            with tf.Session() as sess:
                summary_writer = tf.summary.FileWriter(self.output_folder)
                for summary_op in summaries:
                    text = sess.run(summary_op)
                    summary_writer.add_summary(text, 0)
            summary_writer.close()

        self.parameters_dict = parameters_dict

        # TRAIN
        logging.info("Total number of model parameters: {}".format(self.model.count_params()))

        train_data_generator = self.train_dataset_manager.keras_generator_train()

        if load_all_data_in_memory:  # noqa: F821
            # Train will all the data loaded in memory
            training_history = self.model.fit(x=train_data[0],
                                              y=train_data[1],
                                              batch_size=self.train_dataset_manager.batch_size,
                                              epochs=parameters_dict['num_epochs'],
                                              validation_data=validation_data,
                                              shuffle=True,
                                              callbacks=my_callbacks,
                                              )
        else:
            training_history = self.model.fit_generator(train_data_generator,
                                                        training_steps_per_epoch,
                                                        epochs=parameters_dict['num_epochs'],
                                                        validation_data=validation_data_generator,
                                                        validation_steps=validation_steps,
                                                        callbacks=my_callbacks,
                                                        use_multiprocessing=False,
                                                        max_queue_size=5,
                                                        # workers=20,
                                                        )

        total_time = time.time() - start
        # logging.info(training_history)
        logging.info('Total training time: {}. ({} s/epoch)'.format(datetime.timedelta(seconds=total_time),
                                                                    float(total_time) / parameters_dict['num_epochs']))

        # Write the content of the history object to a file
        logging.debug("Saving history")
        with open(self.output_folder + '/trainHistoryDict.txt', 'wb') as f:
            pickle.dump(training_history.history, f)


    # def predict(self, input_data, model_folder):
    #     raise NotImplementedError()

    def load_prediction_data(self, input_data):
        raise NotImplementedError("This method should be implemented in the child class")

    def predict(self, input_data, tf_model_server, parameters_dict=None, model_folder=None, model_name='model.h5',
                tfms_params=None, server_gpu='10.0.0.101', server_port=9500, model_version=0):
        """
        Perform inference on unlabeled data.
        :param input_data: data to perform inference on. It will be loaded and formatted to the network according to the
                           load_prediction_data and format_data_to_network methods.
        :param tf_model_server: bool. Whether to make inference on the LOCAL machine or using the REMOTE model server.
        :param parameters_dict: dictionary of parameters to build the network.
        :param model_folder: string. Path to the folder containing the model to be used on the LOCAL machine.
        :param model_name: string. Name of the model to use on the LOCAL machine.
        :param tfms_params: dictionary of parameters regarding the models in the REMOTE model server.
        :param server_gpu: string. Name (ex: gpu01) or IP address (ex: 10.0.0.3) of the GPU that is running the REMOTE model server.
        :param server_port: integer. Port to connect to the desired REMOTE server in the server_gpu.
        :param model_version: integer. Version of the model in the REMOTE model server. If set to 0, the latest
                              available version will be selected.
        :return: prediction(s).
        """

        test_data = self.load_prediction_data(input_data)
        test_data = self.format_data_to_network(test_data)

        if tf_model_server == False:
            # print('Predictions will be made loading the model into memory.')
            return self.predict_local(parameters_dict, test_data, model_folder, model_name)
        elif tf_model_server == True:
            # print('Predictions will be made using the remote model server.')
            self.model_version   = model_version
            self.tfms_params     = tfms_params
            self.tfms_model_name = self.tfms_params['model_name']
            return self.predict_tfms(test_data, server_gpu, server_port)

    def predict_local(self, parameters_dict, input_data, model_folder, model_name):
        # Build the model
        network = self.build_network(parameters_dict, compile_model=False, h5_file_path=model_folder + model_name)
        model = network.model

        # Make predictions
        predictions = model.predict(input_data, batch_size=parameters_dict['batch_size'], verbose=1)

        return predictions

    def predict_tfms(self, input_data, server_gpu, server_port):
        # The client libraries are only needed to use a remote server
        import grpc
        from tensorflow_serving.apis import prediction_service_pb2_grpc

        # Set up a channel to connect to the server via gRPC:
        channel = grpc.insecure_channel(str(server_gpu) + ":" + str(server_port))
        stub = prediction_service_pb2_grpc.PredictionServiceStub(channel)

        # Retrieve model metadata and create a prediction request:
        input_layer, output_layer = self.get_gRPC_metadata(stub)
        request = self.request_gRPC_prediction(input_layer, input_data)

        # Make the request and get the prediction:
        result = stub.Predict(request)
        predictions = result.outputs[output_layer].float_val

        return predictions

    def get_gRPC_metadata(self, stub):
        """
        Connect to the remote tfms via gRPC, and retrieve model information (needed to make prediction requests).
        :param stub: gRPC stub to connect to the remote server.
        :return name of both the input and output layers of the model.
        """

        from google.protobuf.json_format import MessageToJson
        from tensorflow_serving.apis import get_model_metadata_pb2

        # Retrieve metadata regarding model versions in the remote server:
        request_metadata = get_model_metadata_pb2.GetModelMetadataRequest()
        request_metadata.model_spec.name = self.tfms_model_name
        request_metadata.metadata_field.append("signature_def")
        metadata = stub.GetModelMetadata(request_metadata)
        metadata = json.loads(MessageToJson(metadata))
        latest_model_version = int(metadata['modelSpec']['version'])

        # Make sure the Engine (class TFMSConfig) is updated with the latest changes to the server:
        model_version_choices = self.tfms_params['model_versions']
        if latest_model_version > np.max(model_version_choices):
            warnings.warn(
                "The code needs to be updated (class TFMSConfig, key 'model_version_choices') to include the latest model version "
                "(the newest version is [{}], but the available choices are {})".format(latest_model_version,
                                                                                        model_version_choices))

        # If no model version has been specified (0), the latest version will be selected:
        if self.model_version == 0:
            self.model_version = latest_model_version

        if self.model_version != latest_model_version:
            # Retrieve metadata of the specific version:
            request_metadata.model_spec.version.value = self.model_version
            request_metadata.metadata_field.append("signature_def")
            metadata = stub.GetModelMetadata(request_metadata)
            metadata = json.loads(MessageToJson(metadata))

        # Retrieve the name of the input layer of the selected model version:
        input_layer = str(metadata['metadata']['signature_def']['signatureDef']['serving_default']['inputs'])
        input_layer = input_layer.split('\'')[1]
        # Retrieve the name of the output layer of the selected model version:
        output_layer = str(metadata['metadata']['signature_def']['signatureDef']['serving_default']['outputs'])
        output_layer = output_layer.split('\'')[1]
        # print('Using {} version {}.\n'.format(self.tfms_model_name, self.model_version))

        return (input_layer, output_layer)

    def request_gRPC_prediction(self, input_layer, input_data):
        """
        Create a prediction request to the gRPC server.
        :param input_layer: string. Name of the model's input layer.
        :param test_data_x: numpy array. Data to make the prediction on.
        :return request.
        """
        from tensorflow_serving.apis import predict_pb2

        # Make the prediction request:
        request = predict_pb2.PredictRequest()
        request.model_spec.name = self.tfms_model_name
        request.model_spec.signature_name = 'serving_default'
        request.model_spec.version.value = self.model_version
        request.inputs[input_layer].CopyFrom(tf.make_tensor_proto(input_data[0],
                                                                  dtype=tf.float32,
                                                                  shape=(1,) + input_data[0].shape))
        return request


## THIS CODE IS MEANT BE USED ONLY AS AN EXAMPLE!!
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Lung registration')
    parser.add_argument('--operation', help="TRAIN / TEST, etc.", type=str, required=True, choices=['TRAIN', 'TEST'])
    parser.add_argument('--params_file', type=str, help="Parameters file", required=True)
    parser.add_argument('--output_folder', type=str, help="Program output logging folder (additional)")

    args = parser.parse_args()

    current_folder = os.path.dirname(os.path.realpath(__file__))
    default_output_folder = os.path.realpath(os.path.join(current_folder, "..", "output"))
    output_folder = args.output_folder if args.output_folder else default_output_folder

    try:
        if not os.path.isdir(output_folder):
            print ("Creating output folder " + output_folder)
            os.makedirs(output_folder)
    except:
        # Default output folder
        output_folder = default_output_folder
        if not os.path.isdir(output_folder):
            print ("Creating output folder " + output_folder)
            os.makedirs(output_folder)

    pdict = Utils.read_parameters_dict(args.params_file)
    output_folder = os.path.join(output_folder, "{}_{}".format(pdict['network_description'], Utils.now()))
    os.makedirs(output_folder)

    Utils.configure_loggers(default_level=logging.INFO, log_file=os.path.join(output_folder, "output.log"),
                            file_logging_level=logging.DEBUG)

    e = Engine(pdict, output_folder)

    if args.operation == 'TRAIN':
        e.train()
    elif args.operation == 'PREDICT':
        pass