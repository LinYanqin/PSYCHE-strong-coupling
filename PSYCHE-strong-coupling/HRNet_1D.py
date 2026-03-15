from __future__ import print_function
import keras
import tensorflow as tf
from keras import backend as K
from keras.layers import merge, Input,UpSampling2D, Conv2D,concatenate,ZeroPadding2D, Conv2DTranspose,\
    AveragePooling2D,add, SeparableConv2D
from keras.layers.pooling import MaxPooling2D, GlobalAveragePooling2D
from keras.layers.core import Dense, Dropout, Activation
from keras.layers import BatchNormalization, Dropout, Flatten, Lambda
from keras.layers.advanced_activations import ELU, LeakyReLU
from keras.optimizers import Adam, RMSprop, SGD
from keras.regularizers import l2
from keras.layers.noise import GaussianDropout
from keras.models import Model
import numpy as np
from model_logic2 import *
g_init = tf.random_normal_initializer(1.,0.02)
from keras import layers
from keras.applications.imagenet_utils import (decode_predictions,
                                               preprocess_input)
from keras.preprocessing import image
from keras.utils.data_utils import get_file
s=15
def conv2_x(input_tensor, filters, stage, block, w_init):
    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'

    con = SeparableConv2D(filters, (s, 1), strides=(1, 1), activation=None,
                            name=conv_name_base + '2a', kernel_initializer=w_init,
                            bias_initializer='zeros', padding='same')(input_tensor)
    bn = BatchNormalization(gamma_initializer=g_init,name=bn_name_base + '2a')(con)
    ac = LeakyReLU(alpha=0.2)(bn)

    con = SeparableConv2D(filters, (s, 1), strides=(1, 1), activation=None,
                            name=conv_name_base + '2b', kernel_initializer=w_init,
                            bias_initializer='zeros', padding='same')(ac)
    bn = BatchNormalization(gamma_initializer=g_init,name=bn_name_base + '2b')(con)
    conv2_x_add = layers.add([bn, input_tensor])

    ac = LeakyReLU(alpha=0.2)(conv2_x_add)
    ac = Dropout(0.4)(ac)
    return ac

def multi_scale_conv(input_tensor, filters, w_init):
    conv1 = SeparableConv2D(filters, (9, 1), strides=(1, 1), activation=None,
                            kernel_initializer=w_init, bias_initializer='zeros', padding='same')(input_tensor)
    bn1 = BatchNormalization(gamma_initializer=g_init)(conv1)
    ac1 = LeakyReLU(alpha=0.2)(bn1)
    conv11 = SeparableConv2D(filters, (9, 1), strides=(1, 1), activation=None,
                            kernel_initializer=w_init, bias_initializer='zeros', padding='same')(ac1)
    bn11 = BatchNormalization(gamma_initializer=g_init)(conv11)
    ac11 = LeakyReLU(alpha=0.2)(bn11)

    conv3 = SeparableConv2D(filters, (15, 1), strides=(1, 1), activation=None,
                            kernel_initializer=w_init, bias_initializer='zeros', padding='same')(input_tensor)
    bn3 = BatchNormalization(gamma_initializer=g_init)(conv3)
    ac3 = LeakyReLU(alpha=0.2)(bn3)
    conv33 = SeparableConv2D(filters, (15, 1), strides=(1, 1), activation=None,
                            kernel_initializer=w_init, bias_initializer='zeros', padding='same')(ac3)
    bn33 = BatchNormalization(gamma_initializer=g_init)(conv33)
    ac33 = LeakyReLU(alpha=0.2)(bn33)


    conv5 = SeparableConv2D(filters, (21, 1), strides=(1, 1), activation=None,
                            kernel_initializer=w_init, bias_initializer='zeros', padding='same')(input_tensor)
    bn5 = BatchNormalization(gamma_initializer=g_init)(conv5)
    ac5 = LeakyReLU(alpha=0.2)(bn5)
    conv55 = SeparableConv2D(filters, (21, 1), strides=(1, 1), activation=None,
                            kernel_initializer=w_init, bias_initializer='zeros', padding='same')(ac5)
    bn55 = BatchNormalization(gamma_initializer=g_init)(conv55)
    ac55 = LeakyReLU(alpha=0.2)(bn55)

    concat = concatenate([ac11, ac33, ac55], axis=-1)

    final_conv = SeparableConv2D(filters, (1, 1), strides=(1, 1), activation=None,
                                 kernel_initializer=w_init, bias_initializer='zeros', padding='same')(concat)
    final_bn = BatchNormalization(gamma_initializer=g_init)(final_conv)
    final_ac = LeakyReLU(alpha=0.2)(final_bn)
    final_ac = Dropout(0.4)(final_ac)

    return final_ac

def ResNet50(img_rows, img_cols, color_type=1, num_class=1):
    w_init = 'glorot_normal'
    filters = 64

    global bn_axis
    if K.image_data_format() == 'channels_last':
        bn_axis = 3
        img_input = Input(shape=(img_rows, img_cols, color_type), name='main_input')
    else:
        bn_axis = 1
        img_input = Input(shape=(color_type, img_rows, img_cols), name='main_input')

    x = SeparableConv2D(filters, (1, 1), strides=(1, 1), activation=None, kernel_initializer=w_init,
                                  bias_initializer='zeros', padding='same')(img_input)
    x = BatchNormalization(name='bn_conv1')(x)
    x = LeakyReLU(alpha=0.2)(x)

    x1 = multi_scale_conv(x, filters, w_init)
    x2 = multi_scale_conv(x1, filters, w_init)
    conv2_x_add1 = layers.add([x, x2])
    x3 = LeakyReLU(alpha=0.2)(conv2_x_add1)
    x3 = Dropout(0.4)(x3)

    x4 = conv2_x(x3, filters, 2, 'f', w_init)
    x5 = conv2_x(x4, filters, 2, 'g', w_init)
    x6 = conv2_x(x5, filters, 2, 'h', w_init)
    x7 = conv2_x(x6 , filters, 2, 'i', w_init)
    x8 = conv2_x(x7, filters, 2, 'k', w_init)

    x11 = SeparableConv2D(16, (s, 1), strides=(1, 1), activation=None, kernel_initializer=w_init,
                        bias_initializer='zeros', padding='same')(x8)
    x11 = BatchNormalization(name='bn_conv2')(x11)
    x11 = LeakyReLU(alpha=0.2)(x11)
    x12 = SeparableConv2D(4, (s, 1), strides=(1, 1), activation=None, kernel_initializer=w_init,
                        bias_initializer='zeros', padding='same')(x11)
    x12 = BatchNormalization(name='bn_conv3')(x12)
    x12 = LeakyReLU(alpha=0.2)(x12)

    x13 = SeparableConv2D(num_class, (1, 1), strides=(1, 1), activation='relu', name='output',
                        kernel_initializer = w_init, bias_initializer='zeros', padding='same',
                        kernel_regularizer=l2(1e-3))(x12)

    model = Model(input=[img_input], output=x13)
    return model
