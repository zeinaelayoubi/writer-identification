import tensorflow as tf

BN_MOMENTUM = 0.9997
CONV_WEIGHT_DECAY = 0.0005
FC_WEIGHT_DECAY = 0.0005

print("working")
# Print available devices (CPU/GPU)
physical_devices = tf.config.list_physical_devices()
print("Available devices:")
for device in physical_devices:
    print(device)

# Specifically check for GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("✅ TensorFlow is using GPU")
    for gpu in gpus:
        print("GPU details:", gpu)
else:
    print("⚠ No GPU found or being used. Running on CPU.")

l2 = tf.keras.regularizers.l2

def residual_stack(x, in_channels, internal_channels, out_channels, first_stride, n_blocks, use_bottleneck, training, name_prefix):
    for i in range(n_blocks):
        strides = (first_stride, first_stride) if i == 0 else (1, 1)
        shortcut = x

        if in_channels != out_channels:
            shortcut = tf.keras.layers.Conv2D(out_channels, 1, strides=strides,
                                              padding="same",
                                              kernel_initializer='he_normal',
                                              kernel_regularizer=l2(CONV_WEIGHT_DECAY),
                                              name=f"{name_prefix}proj{i}_conv")(shortcut)
            shortcut = tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM,
                                                          name=f"{name_prefix}proj{i}_bn")(shortcut, training=training)

        if use_bottleneck:
            x = tf.keras.layers.Conv2D(internal_channels, 1, strides=strides, padding="same",
                                       kernel_initializer='he_normal',
                                       kernel_regularizer=l2(CONV_WEIGHT_DECAY),
                                       name=f"{name_prefix}_{i}_conv1")(x)
            x = tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM,
                                                   name=f"{name_prefix}_{i}_bn1")(x, training=training)
            x = tf.keras.layers.ReLU(name=f"{name_prefix}_{i}_relu1")(x)

            x = tf.keras.layers.Conv2D(internal_channels, 3, padding="same",
                                       kernel_initializer='he_normal',
                                       kernel_regularizer=l2(CONV_WEIGHT_DECAY),
                                       name=f"{name_prefix}_{i}_conv2")(x)
            x = tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM,
                                                   name=f"{name_prefix}_{i}_bn2")(x, training=training)
            x = tf.keras.layers.ReLU(name=f"{name_prefix}_{i}_relu2")(x)

            x = tf.keras.layers.Conv2D(out_channels, 1, padding="same",
                                       kernel_initializer='he_normal',
                                       kernel_regularizer=l2(CONV_WEIGHT_DECAY),
                                       name=f"{name_prefix}_{i}_conv3")(x)
            x = tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM,
                                                   name=f"{name_prefix}_{i}_bn3")(x, training=training)
        else:
            x = tf.keras.layers.Conv2D(internal_channels, 3, strides=strides, padding="same",
                                       kernel_initializer='he_normal',
                                       kernel_regularizer=l2(CONV_WEIGHT_DECAY),
                                       name=f"{name_prefix}_{i}_conv1")(x)
            x = tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM,
                                                   name=f"{name_prefix}_{i}_bn1")(x, training=training)
            x = tf.keras.layers.ReLU(name=f"{name_prefix}_{i}_relu1")(x)

            x = tf.keras.layers.Conv2D(out_channels, 3, padding="same",
                                       kernel_initializer='he_normal',
                                       kernel_regularizer=l2(CONV_WEIGHT_DECAY),
                                       name=f"{name_prefix}_{i}_conv2")(x)
            x = tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM,
                                                   name=f"{name_prefix}_{i}_bn2")(x, training=training)

        x = tf.keras.layers.Add(name=f"{name_prefix}_{i}_add")([x, shortcut])
        x = tf.keras.layers.ReLU(name=f"{name_prefix}_{i}_out_relu")(x)

        in_channels = out_channels

    return x


def build_resnet(input_tensor, training, n_blocks):
    x = tf.cast(input_tensor, tf.float32)

    x = tf.keras.layers.Conv2D(16, 3, padding="same", kernel_initializer='he_normal',
                               kernel_regularizer=l2(CONV_WEIGHT_DECAY), name="conv1")(x)
    x = tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM, name="bn_conv1")(x, training=training)
    x = tf.keras.layers.ReLU(name="relu_conv1")(x)

    x = residual_stack(x, 16, 16, 16, 1, n_blocks, False, training, "res2")
    x = residual_stack(x, 16, 32, 32, 2, n_blocks, False, training, "res3")
    x = residual_stack(x, 32, 64, 64, 2, n_blocks, False, training, "res4")

    x = tf.keras.layers.GlobalAveragePooling2D(name="avg_pool")(x)
    features = x  # features before logits
    logits = tf.keras.layers.Dense(5000, kernel_initializer=tf.keras.initializers.TruncatedNormal(stddev=0.01),
                                   kernel_regularizer=l2(FC_WEIGHT_DECAY), name="logits")(x)
    return logits, features


def ResNetModel(depth, input_shape):
    inputs = tf.keras.Input(shape=input_shape)
    logits, features = build_resnet(inputs, training=True, n_blocks={20: 3, 56: 9, 110: 18}[depth])
    model = tf.keras.Model(inputs=inputs, outputs=[logits, features], name=f"ResNet{depth}")
    return model

