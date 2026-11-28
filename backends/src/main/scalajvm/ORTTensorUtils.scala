package org.emergentorder.onnx.backends

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtUtil
import ai.onnxruntime.TensorInfo.OnnxTensorType.*
import org.emergentorder.onnx.Tensors.*

import java.nio.*

import compiletime.asMatchable
//import scala.jdk.OptionConverters._

object ORTTensorUtils {

   def getOnnxTensor[T <: Supported ](arr: IArray[T], shape: Array[Long], env: OrtEnvironment): OnnxTensor = {
      arr.asMatchable match {
         case arrB: Array[Byte]    => getTensorByte(arrB, shape, env)
         case arrS: Array[Short]   => getTensorShort(arrS, shape, env)
         case arrD: Array[Double]  => getTensorDouble(arrD, shape, env)
         case arrF: Array[Float]   => getTensorFloat(arrF, shape, env)
         case arrI: Array[Int]     => getTensorInt(arrI, shape, env)
         case arrL: Array[Long]    => getTensorLong(arrL, shape, env)
         case arrBool: Array[Boolean] => getTensorBoolean(arrBool, shape, env)
         case arrS: Array[String]  => getTensorString(arrS, shape, env)
      }
   }

   private def getTensorByte(
       arr: Array[Byte],
       shape: Array[Long],
       env: OrtEnvironment
   ): OnnxTensor = {
      val buffDirect: ByteBuffer =
         ByteBuffer.allocateDirect(arr.size).order(ByteOrder.nativeOrder())
      buffDirect.put(arr)
      buffDirect.rewind()
      OnnxTensor.createTensor(env, buffDirect, shape.map(_.toLong))
   }

   private def getTensorShort(
       arr: Array[Short],
       shape: Array[Long],
       env: OrtEnvironment
   ): OnnxTensor = {
      val buffDirect: ByteBuffer =
         ByteBuffer.allocateDirect(arr.size * 2).order(ByteOrder.nativeOrder())
      val buffSDirect: ShortBuffer = buffDirect.asShortBuffer
      buffSDirect.put(arr)
      buffSDirect.rewind()
      OnnxTensor.createTensor(env, buffSDirect, shape.map(_.toLong))
   }

   private def getTensorDouble(
       arr: Array[Double],
       shape: Array[Long],
       env: OrtEnvironment
   ): OnnxTensor = {
      val buffDirect: ByteBuffer =
         ByteBuffer.allocateDirect(arr.size * 8).order(ByteOrder.nativeOrder())
      val buffDDirect: DoubleBuffer = buffDirect.asDoubleBuffer
      buffDDirect.put(arr)
      buffDDirect.rewind()
      OnnxTensor.createTensor(env, buffDDirect, shape.map(_.toLong))
   }

   private def getTensorInt(arr: Array[Int], shape: Array[Long], env: OrtEnvironment): OnnxTensor = {
      val buffDirect: ByteBuffer =
         ByteBuffer.allocateDirect(arr.size * 4).order(ByteOrder.nativeOrder())
      val buffIDirect: IntBuffer = buffDirect.asIntBuffer
      buffIDirect.put(arr)
      buffIDirect.rewind()
      OnnxTensor.createTensor(env, buffIDirect, shape.map(_.toLong))
   }

   private def getTensorLong(
       arr: Array[Long],
       shape: Array[Long],
       env: OrtEnvironment
   ): OnnxTensor = {
      val buffDirect: ByteBuffer =
         ByteBuffer.allocateDirect(arr.size * 8).order(ByteOrder.nativeOrder())
      val buffLDirect: LongBuffer = buffDirect.asLongBuffer
      buffLDirect.put(arr)
      buffLDirect.rewind()
      OnnxTensor.createTensor(env, buffLDirect, shape.map(_.toLong))
   }

   private def getTensorFloat(
       arr: Array[Float],
       shape: Array[Long],
       env: OrtEnvironment
   ): OnnxTensor = {
      val buffFDirect: java.nio.FloatBuffer =
         ByteBuffer.allocateDirect(arr.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer
      buffFDirect.put(arr)
      buffFDirect.rewind()
      if buffFDirect.isDirect then
         val tens = OnnxTensor.createTensor(env, buffFDirect, shape.map(_.toLong))
         if !tens.ownsBuffer() then // .getFloatBuffer.isDirect)
            tens
         else throw new Exception("GGG")
      else throw new Exception("FFFF")
   }

   private def getTensorString(
       arr: Array[String],
       shape: Array[Long],
       env: OrtEnvironment
   ): OnnxTensor = {
      // working around: https://github.com/microsoft/onnxruntime/issues/7358
      if shape.size == 0 || (shape.size == 1 && shape(0) == 1) then {
         OnnxTensor.createTensor(env, arr)
      } else {
         val tensorIn = OrtUtil.reshape(arr, shape.map(_.toLong))
         OnnxTensor.createTensor(env, tensorIn)
      }
   }

   private def getTensorBoolean(
       arr: Array[Boolean],
       shape: Array[Long],
       env: OrtEnvironment
   ): OnnxTensor = {
      // working around: https://github.com/microsoft/onnxruntime/issues/7358
      if shape.size == 0 || (shape.size == 1 && shape(0) == 1) then {
         OnnxTensor.createTensor(env, arr)
      } else {

         val tensorIn = OrtUtil.reshape(arr, shape.map(_.toLong))
         OnnxTensor.createTensor(env, tensorIn)

      }
   }

   def getArrayFromOnnxTensor[T <: org.emergentorder.onnx.Tensors.Supported](value: OnnxTensor): Array[T] = { 
      val dtype                = value.getInfo.onnxType
      given CanEqual[Any, Any] = CanEqual.derived
      val arr: Array[Float] | Array[Double] | Array[Int] | Array[Short] | Array[Long] | Array[Byte] | Array[Boolean]                 = dtype.nn match {
         // can't avoid null here, it comes from ORT
         case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT => {
            value.getFloatBuffer.array()
         }
         case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE => {
            value.getDoubleBuffer.array()

         }
         case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 => {
            value.getByteBuffer.array()

         }
         case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16 => {
            value.getShortBuffer.array()

         }
         case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 => {
            value.getIntBuffer.array()

         }
         case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 => {
            value.getLongBuffer.array()

         }
         case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL => {

            value.getByteBuffer.array().map(x => if x == 1 then true else false)
         }
         case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING => ??? //TODO
         case ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED | ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 | ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16 |
             ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32 | ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64 |
             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 | ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64 |
             ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128 | ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16 |
             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN |
             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ |
             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2 |
             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ =>
            ??? // Unsupported
      }
      value.close
      arr.asInstanceOf[Array[T]]
   }
}
