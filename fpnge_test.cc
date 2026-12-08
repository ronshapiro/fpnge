// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "fpnge.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <ios>
#include <iterator>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "lodepng.h"

namespace fpnge_testing {
namespace {

constexpr std::array<uint8_t, 8> kPngSignature = {0x89, 0x50, 0x4E, 0x47,
                                                  0x0D, 0x0A, 0x1A, 0x0A};

struct PngChunk {
  std::string name;
  std::string data;

  friend bool operator==(const PngChunk& lhs, const PngChunk& rhs) = default;
};

std::string EscapeBytes(std::string_view bytes) {
  static constexpr char kHexDigits[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size());
  for (const unsigned char ch : bytes) {
    switch (ch) {
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      default:
        if (ch >= 0x20 && ch < 0x7F) {
          out.push_back(static_cast<char>(ch));
        } else {
          out += "\\x";
          out.push_back(kHexDigits[(ch >> 4) & 0x0F]);
          out.push_back(kHexDigits[ch & 0x0F]);
        }
        break;
    }
  }
  return out;
}

std::string FormatChunk(const PngChunk& chunk) {
  constexpr size_t kMaxPreviewBytes = 32;
  const std::string_view preview =
      std::string_view(chunk.data).substr(0, kMaxPreviewBytes);
  std::ostringstream oss;
  oss << "{name: \"" << EscapeBytes(chunk.name)
      << "\", size: " << chunk.data.size() << ", data: \""
      << EscapeBytes(preview)
      << (chunk.data.size() > kMaxPreviewBytes ? "..." : "") << "\"}";
  return oss.str();
}

std::string FormatChunkList(std::span<const PngChunk> chunks) {
  std::string out = "[";
  for (size_t i = 0; i < chunks.size(); ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += FormatChunk(chunks[i]);
  }
  out += "]";
  return out;
}

struct DecodedPng {
  size_t width = 0;
  size_t height = 0;
  size_t bit_depth = 0;
  LodePNGColorType color_type = LCT_MAX_OCTET_VALUE;
  std::vector<uint8_t> pixels;
  std::vector<PngChunk> ancillary_chunks;
};

struct EncodeAndDecodePngArgs {
  size_t bytes_per_channel;
  size_t num_channels;
  std::span<const uint8_t> raw_pixels;
  size_t width;
  size_t height;
  std::optional<size_t> row_stride = std::nullopt;
  const FPNGEOptions* options = nullptr;
};

struct EncodeDecodeResult {
  std::optional<DecodedPng> decoded;
  std::string error;

  bool ok() const { return decoded.has_value(); }
};

LodePNGColorType GetExpectedColorType(const size_t num_channels) {
  switch (num_channels) {
    case 1:
      return LCT_GREY;
    case 2:
      return LCT_GREY_ALPHA;
    case 3:
      return LCT_RGB;
    case 4:
      return LCT_RGBA;
    default:
      return LCT_MAX_OCTET_VALUE;
  }
}

std::vector<uint8_t> ConvertToExpectedRgbOrder(
    std::span<const uint8_t> raw_pixels, const size_t row_stride,
    const size_t width, const size_t height, const size_t bytes_per_channel,
    const size_t num_channels, const FPNGEColorChannelOrder channel_order) {
  const size_t bytes_per_pixel = bytes_per_channel * num_channels;
  const size_t bytes_per_line = bytes_per_pixel * width;
  std::vector<uint8_t> expected_pixels(bytes_per_line * height);

  for (size_t y = 0; y < height; ++y) {
    const std::span<const uint8_t> src_row =
        raw_pixels.subspan(y * row_stride, bytes_per_line);
    uint8_t* dst_row = expected_pixels.data() + y * bytes_per_line;

    if (channel_order == FPNGE_ORDER_RGB || num_channels <= 2) {
      std::memcpy(dst_row, src_row.data(), bytes_per_line);
      continue;
    }

    if (bytes_per_channel == 1) {
      for (size_t x = 0; x < width; ++x) {
        const uint8_t* src_pixel = src_row.data() + x * num_channels;
        uint8_t* dst_pixel = dst_row + x * num_channels;
        dst_pixel[0] = src_pixel[2];  // Blue -> Red
        dst_pixel[1] = src_pixel[1];  // Green
        dst_pixel[2] = src_pixel[0];  // Red -> Blue
        if (num_channels == 4) {
          dst_pixel[3] = src_pixel[3];  // Alpha
        }
      }
    } else {
      // 16-bit channels (2 bytes per channel).
      for (size_t x = 0; x < width; ++x) {
        const uint8_t* src_pixel = src_row.data() + x * num_channels * 2;
        uint8_t* dst_pixel = dst_row + x * num_channels * 2;
        // Channel 0 (src bytes 0, 1) and channel 2 (src bytes 4, 5) swapped.
        dst_pixel[0] = src_pixel[4];
        dst_pixel[1] = src_pixel[5];
        dst_pixel[2] = src_pixel[2];
        dst_pixel[3] = src_pixel[3];
        dst_pixel[4] = src_pixel[0];
        dst_pixel[5] = src_pixel[1];
        if (num_channels == 4) {
          dst_pixel[6] = src_pixel[6];
          dst_pixel[7] = src_pixel[7];
        }
      }
    }
  }

  return expected_pixels;
}

std::vector<PngChunk> BuildExpectedAncillaryChunks(
    const FPNGEOptions* options) {
  std::vector<PngChunk> expected;
  if (options == nullptr) {
    return expected;
  }
  if (options->cicp_colorspace == FPNGE_CICP_PQ) {
    expected.push_back(PngChunk{"cICP", std::string("\x09\x10\x00\x01", 4)});
  }
  for (int i = 0; i < options->num_additional_chunks; ++i) {
    const FPNGEAdditionalChunk& chunk = options->additional_chunks[i];
    std::string data;
    if (chunk.data != nullptr && chunk.data_size > 0) {
      data.assign(chunk.data, static_cast<size_t>(chunk.data_size));
    }
    expected.push_back(PngChunk{std::string(chunk.name, 4), std::move(data)});
  }
  return expected;
}

EncodeDecodeResult MakeError(std::string message) {
  return EncodeDecodeResult{std::nullopt, std::move(message)};
}

EncodeDecodeResult EncodeAndDecodePng(const EncodeAndDecodePngArgs& args) {
  if (args.bytes_per_channel != 1 && args.bytes_per_channel != 2) {
    return MakeError("Unsupported bytes_per_channel: " +
                     std::to_string(args.bytes_per_channel));
  }
  if (args.num_channels < 1 || args.num_channels > 4) {
    return MakeError("Unsupported num_channels: " +
                     std::to_string(args.num_channels));
  }
  if (args.width == 0 || args.height == 0) {
    return MakeError("Image dimensions must be positive, got " +
                     std::to_string(args.width) + "x" +
                     std::to_string(args.height));
  }
  const size_t min_row_stride =
      args.width * args.bytes_per_channel * args.num_channels;
  const size_t row_stride = args.row_stride.value_or(min_row_stride);
  if (row_stride < min_row_stride) {
    return MakeError("row_stride (" + std::to_string(row_stride) +
                     ") is smaller than line size (" +
                     std::to_string(min_row_stride) + ")");
  }
  const size_t required_input_bytes =
      (args.height - 1) * row_stride + min_row_stride;
  if (args.raw_pixels.size() < required_input_bytes) {
    return MakeError("raw_pixels size (" +
                     std::to_string(args.raw_pixels.size()) +
                     ") is smaller than required (" +
                     std::to_string(required_input_bytes) + ")");
  }

  size_t extra_chunk_bytes = 0;
  if (args.options != nullptr) {
    if (args.options->cicp_colorspace == FPNGE_CICP_PQ) {
      extra_chunk_bytes += 32;
    }
    if (args.options->num_additional_chunks < 0 ||
        (args.options->num_additional_chunks > 0 &&
         args.options->additional_chunks == nullptr)) {
      return MakeError(
          "Invalid additional_chunks configuration in FPNGEOptions.");
    }
    for (int i = 0; i < args.options->num_additional_chunks; ++i) {
      const FPNGEAdditionalChunk& chunk = args.options->additional_chunks[i];
      if (chunk.data_size < 0 ||
          (chunk.data == nullptr && chunk.data_size > 0)) {
        return MakeError("Invalid additional PNG chunk payload or data_size.");
      }
      extra_chunk_bytes += 12 + static_cast<size_t>(chunk.data_size);
    }
  }

  const size_t alloc_size =
      FPNGEOutputAllocSize(args.bytes_per_channel, args.num_channels,
                           args.width, args.height) +
      extra_chunk_bytes + 16;
  std::vector<uint8_t> output_buffer(alloc_size, 0);

  const size_t encoded_size = FPNGEEncode(
      args.bytes_per_channel, args.num_channels, args.raw_pixels.data(),
      args.width, row_stride, args.height, output_buffer.data(), args.options);
  if (encoded_size == 0 || encoded_size + 4 > output_buffer.size()) {
    return MakeError("FPNGEEncode returned invalid encoded size " +
                     std::to_string(encoded_size) + " for buffer size " +
                     std::to_string(output_buffer.size()));
  }
  if (encoded_size < kPngSignature.size() ||
      std::memcmp(output_buffer.data(), kPngSignature.data(),
                  kPngSignature.size()) != 0) {
    return MakeError("Encoded output lacks valid PNG signature.");
  }

  lodepng::State state;
  unsigned int inspected_width = 0;
  unsigned int inspected_height = 0;
  if (const unsigned int inspect_error =
          lodepng_inspect(&inspected_width, &inspected_height, &state,
                          output_buffer.data(), encoded_size);
      inspect_error != 0) {
    return MakeError(std::string("LodePNG inspect failed: ") +
                     lodepng_error_text(inspect_error));
  }

  std::vector<unsigned char> decoded_pixels;
  unsigned int decoded_width = 0;
  unsigned int decoded_height = 0;
  if (const unsigned int decode_error = lodepng::decode(
          decoded_pixels, decoded_width, decoded_height, output_buffer.data(),
          encoded_size, state.info_png.color.colortype,
          state.info_png.color.bitdepth);
      decode_error != 0) {
    return MakeError(std::string("LodePNG decode failed: ") +
                     lodepng_error_text(decode_error));
  }
  if (decoded_width != inspected_width || decoded_height != inspected_height) {
    return MakeError(
        "LodePNG decoded dimensions differ from inspected PNG header.");
  }

  const size_t decoded_byte_size = lodepng_get_raw_size(
      decoded_width, decoded_height, &state.info_png.color);
  if (decoded_pixels.size() != decoded_byte_size) {
    return MakeError("LodePNG decoded byte size (" +
                     std::to_string(decoded_pixels.size()) +
                     ") differs from expected raw size (" +
                     std::to_string(decoded_byte_size) + ")");
  }

  DecodedPng decoded = {
      .width = inspected_width,
      .height = inspected_height,
      .bit_depth = state.info_png.color.bitdepth,
      .color_type = state.info_png.color.colortype,
      .pixels =
          std::vector<uint8_t>(decoded_pixels.begin(), decoded_pixels.end()),
      .ancillary_chunks = {},
  };

  const uint8_t* chunk = output_buffer.data() + kPngSignature.size();
  const uint8_t* const end = output_buffer.data() + encoded_size;
  size_t chunk_index = 0;
  bool saw_idat = false;
  std::string last_chunk_type;
  size_t last_chunk_length = 0;
  while (chunk < end) {
    if (end - chunk < 12 ||
        lodepng_chunk_length(chunk) > static_cast<size_t>(end - chunk - 12)) {
      return MakeError("Truncated PNG chunk in encoded output.");
    }
    if (lodepng_chunk_check_crc(chunk) != 0) {
      return MakeError("Invalid PNG chunk CRC in encoded output.");
    }
    char type_buf[5] = {};
    lodepng_chunk_type(type_buf, chunk);
    const std::string type_str(type_buf);
    const size_t chunk_length = lodepng_chunk_length(chunk);
    if (chunk_index == 0 && type_str != "IHDR") {
      return MakeError("First PNG chunk must be IHDR, got " + type_str);
    }
    if (type_str == "IDAT") {
      saw_idat = true;
    }
    if (type_str != "IHDR" && type_str != "IDAT" && type_str != "IEND") {
      decoded.ancillary_chunks.push_back(PngChunk{
          type_str,
          std::string(
              reinterpret_cast<const char*>(lodepng_chunk_data_const(chunk)),
              chunk_length),
      });
    }
    last_chunk_type = type_str;
    last_chunk_length = chunk_length;
    ++chunk_index;
    chunk = lodepng_chunk_next_const(chunk, end);
  }
  if (chunk != end || chunk_index < 3 || !saw_idat ||
      last_chunk_type != "IEND" || last_chunk_length != 0) {
    std::ostringstream oss;
    oss << "Invalid PNG chunk framing: chunk_count=" << chunk_index
        << ", saw_idat=" << saw_idat << ", last_chunk=" << last_chunk_type
        << "(" << last_chunk_length << "B)";
    return MakeError(oss.str());
  }

  const LodePNGColorType expected_color_type =
      GetExpectedColorType(args.num_channels);
  if (decoded.width != args.width || decoded.height != args.height ||
      decoded.bit_depth != args.bytes_per_channel * 8 ||
      decoded.color_type != expected_color_type) {
    std::ostringstream oss;
    oss << "Decoded header mismatch: got " << decoded.width << "x"
        << decoded.height << " bit_depth=" << decoded.bit_depth
        << " color_type=" << decoded.color_type << ", expected " << args.width
        << "x" << args.height << " bit_depth=" << (args.bytes_per_channel * 8)
        << " color_type=" << expected_color_type;
    return MakeError(oss.str());
  }

  const FPNGEColorChannelOrder expected_order =
      (args.options != nullptr &&
       args.options->channel_order == FPNGE_ORDER_BGR)
          ? FPNGE_ORDER_BGR
          : FPNGE_ORDER_RGB;
  const std::vector<uint8_t> expected_pixels = ConvertToExpectedRgbOrder(
      args.raw_pixels, row_stride, args.width, args.height,
      args.bytes_per_channel, args.num_channels, expected_order);
  if (decoded.pixels.size() != expected_pixels.size()) {
    return MakeError("Decoded pixel buffer size mismatch: got " +
                     std::to_string(decoded.pixels.size()) + ", expected " +
                     std::to_string(expected_pixels.size()));
  }
  for (size_t i = 0; i < expected_pixels.size(); ++i) {
    if (decoded.pixels[i] != expected_pixels[i]) {
      const size_t row = i / min_row_stride;
      const size_t col =
          (i % min_row_stride) / (args.bytes_per_channel * args.num_channels);
      return MakeError(
          "Decoded pixel mismatch at byte " + std::to_string(i) + " (row " +
          std::to_string(row) + ", col " + std::to_string(col) + "): got " +
          std::to_string(static_cast<int>(decoded.pixels[i])) + ", expected " +
          std::to_string(static_cast<int>(expected_pixels[i])));
    }
  }

  const std::vector<PngChunk> expected_ancillary_chunks =
      BuildExpectedAncillaryChunks(args.options);
  if (decoded.ancillary_chunks != expected_ancillary_chunks) {
    return MakeError("Ancillary chunk mismatch: got " +
                     FormatChunkList(decoded.ancillary_chunks) + ", expected " +
                     FormatChunkList(expected_ancillary_chunks));
  }

  return EncodeDecodeResult{std::move(decoded), ""};
}

struct ColorFormat {
  size_t num_channels;
  FPNGEColorChannelOrder channel_order;
  std::string_view name;
};

constexpr ColorFormat kAllColorFormats[] = {
    {1, FPNGE_ORDER_RGB, "Grey"}, {2, FPNGE_ORDER_RGB, "GreyAlpha"},
    {3, FPNGE_ORDER_RGB, "Rgb"},  {4, FPNGE_ORDER_RGB, "Rgba"},
    {3, FPNGE_ORDER_BGR, "Bgr"},  {4, FPNGE_ORDER_BGR, "Bgra"},
};

// Assigns every (x, y, channel, byte_index) a distinct deterministic byte so
// channel-order swaps (including 16-bit high/low byte swaps) and row-stride
// offsets are immediately distinguishable. For formats with alpha (2 or 4
// channels), alpha cycles through boundary transparency values (0, 1, mid,
// max-1, max) and color bytes on alpha == 0 pixels are forced non-zero to
// catch premultiplied-alpha corruption.
std::vector<uint8_t> MakeGradientImage(const size_t width, const size_t height,
                                       const size_t bytes_per_channel,
                                       const size_t num_channels,
                                       const size_t row_stride,
                                       const uint8_t padding_byte = 0) {
  static constexpr uint8_t kAlpha8[] = {0x00, 0x01, 0x80, 0xFE, 0xFF};
  static constexpr uint16_t kAlpha16[] = {0x0000, 0x0001, 0x8001, 0xFFFE,
                                          0xFFFF};
  const bool has_alpha = num_channels == 2 || num_channels == 4;
  std::vector<uint8_t> image(height * row_stride, padding_byte);
  const size_t bytes_per_pixel = bytes_per_channel * num_channels;

  for (size_t y = 0; y < height; ++y) {
    uint8_t* row = image.data() + y * row_stride;
    for (size_t x = 0; x < width; ++x) {
      const size_t alpha_index = (y * width + x) % std::size(kAlpha8);
      const bool is_zero_alpha = has_alpha && alpha_index == 0;
      for (size_t channel = 0; channel < num_channels; ++channel) {
        uint8_t* dst = row + x * bytes_per_pixel + channel * bytes_per_channel;
        if (has_alpha && channel == num_channels - 1) {
          if (bytes_per_channel == 1) {
            dst[0] = kAlpha8[alpha_index];
          } else {
            const uint16_t alpha = kAlpha16[alpha_index];
            dst[0] = static_cast<uint8_t>(alpha >> 8);
            dst[1] = static_cast<uint8_t>(alpha & 0xFF);
          }
          continue;
        }
        for (size_t byte_index = 0; byte_index < bytes_per_channel;
             ++byte_index) {
          uint8_t value = static_cast<uint8_t>(
              (x * 37 + y * 59 + channel * 97 + byte_index * 13 + 11) & 0xFF);
          if (is_zero_alpha) {
            value |= 1;
          }
          dst[byte_index] = value;
        }
      }
    }
  }
  return image;
}

std::vector<uint8_t> MakeWideZeroRunImage(const size_t width,
                                          const size_t height) {
  constexpr size_t kNumChannels = 4;
  std::vector<uint8_t> pixels(height * width * kNumChannels, 0);

  // Embed specific zero runs and non-zero boundaries to exercise long LZ77
  // matches and Adler-32 accumulator flushes across wide rows.
  size_t offset = 0;
  pixels[offset++] = 0xFF;
  offset += 258;  // LZ77 run of 258 zeros
  pixels[offset++] = 0x80;
  offset += 259;  // LZ77 run of 259 zeros
  pixels[offset++] = 0x40;
  offset += 260;  // LZ77 run of 260 zeros
  pixels[offset++] = 0x20;
  offset += 600;  // LZ77 run of 600 zeros
  pixels[offset++] = 0x10;

  std::fill(pixels.begin() + static_cast<std::ptrdiff_t>(offset), pixels.end(),
            0xFF);
  return pixels;
}

std::vector<uint8_t> MakeSmallResidualImage(const size_t width,
                                            const size_t height) {
  constexpr size_t kNumChannels = 4;
  static constexpr int kDiffs[] = {12,  13,  14, 15, -16, -15,
                                   -14, -13, 1,  -1, 2,   -2};
  std::vector<uint8_t> pixels(height * width * kNumChannels, 0);
  uint8_t current_value = 128;
  for (size_t i = 0; i < pixels.size(); ++i) {
    current_value =
        static_cast<uint8_t>(current_value + kDiffs[i % std::size(kDiffs)]);
    pixels[i] = current_value;
  }
  return pixels;
}

std::string PredictorName(const int predictor) {
  switch (predictor) {
    case FPNGE_PREDICTOR_FIXED_NOOP:
      return "Noop";
    case FPNGE_PREDICTOR_FIXED_SUB:
      return "Sub";
    case FPNGE_PREDICTOR_FIXED_TOP:
      return "Top";
    case FPNGE_PREDICTOR_FIXED_AVG:
      return "Avg";
    case FPNGE_PREDICTOR_FIXED_PAETH:
      return "Paeth";
    case FPNGE_PREDICTOR_APPROX:
      return "Approx";
    case FPNGE_PREDICTOR_BEST:
      return "Best";
    default:
      return "Unknown" + std::to_string(predictor);
  }
}

struct TestRunner {
  size_t total_cases = 0;
  size_t total_failures = 0;

  bool Check(const std::string& suite_name, const std::string& case_name,
             const bool ok, const std::string& error) {
    ++total_cases;
    if (!ok) {
      ++total_failures;
      std::fprintf(stderr, "[FAIL] %s/%s: %s\n", suite_name.c_str(),
                   case_name.c_str(), error.c_str());
    }
    return ok;
  }

  void ReportSuite(const std::string& suite_name, const size_t cases_before,
                   const size_t failures_before) const {
    const size_t cases = total_cases - cases_before;
    const size_t failures = total_failures - failures_before;
    if (failures == 0) {
      std::printf("[PASS] %s (%zu cases)\n", suite_name.c_str(), cases);
    } else {
      std::printf("[FAIL] %s (%zu/%zu cases failed)\n", suite_name.c_str(),
                  failures, cases);
    }
  }
};

void TestDefaultOptionsAllFormats(TestRunner& runner) {
  const std::string suite = "TestDefaultOptionsAllFormats";
  const size_t cases_before = runner.total_cases;
  const size_t failures_before = runner.total_failures;
  constexpr size_t kWidth = 17;
  constexpr size_t kHeight = 7;

  for (const size_t bytes_per_channel : {size_t{1}, size_t{2}}) {
    for (size_t num_channels = 1; num_channels <= 4; ++num_channels) {
      const size_t row_stride = kWidth * bytes_per_channel * num_channels;
      const std::vector<uint8_t> pixels = MakeGradientImage(
          kWidth, kHeight, bytes_per_channel, num_channels, row_stride);

      const EncodeDecodeResult result = EncodeAndDecodePng({
          .bytes_per_channel = bytes_per_channel,
          .num_channels = num_channels,
          .raw_pixels = pixels,
          .width = kWidth,
          .height = kHeight,
      });
      const std::string case_name =
          std::to_string(bytes_per_channel * 8) + "Bit" +
          std::string(kAllColorFormats[num_channels - 1].name);
      runner.Check(suite, case_name, result.ok(), result.error);
    }
  }

  runner.ReportSuite(suite, cases_before, failures_before);
}

void TestAllFormatsAndLevels(TestRunner& runner) {
  const std::string suite = "TestAllFormatsAndLevels";
  const size_t cases_before = runner.total_cases;
  const size_t failures_before = runner.total_failures;
  constexpr size_t kWidth = 17;
  constexpr size_t kHeight = 7;

  for (const size_t bytes_per_channel : {size_t{1}, size_t{2}}) {
    for (const ColorFormat& format : kAllColorFormats) {
      const size_t row_stride =
          kWidth * bytes_per_channel * format.num_channels;
      const std::vector<uint8_t> pixels = MakeGradientImage(
          kWidth, kHeight, bytes_per_channel, format.num_channels, row_stride);

      for (int level = 0; level <= 5; ++level) {
        FPNGEOptions options;
        FPNGEFillOptions(&options, level, FPNGE_CICP_NONE);
        options.channel_order = format.channel_order;

        const EncodeDecodeResult result = EncodeAndDecodePng({
            .bytes_per_channel = bytes_per_channel,
            .num_channels = format.num_channels,
            .raw_pixels = pixels,
            .width = kWidth,
            .height = kHeight,
            .options = &options,
        });
        const std::string case_name = std::to_string(bytes_per_channel * 8) +
                                      "Bit" + std::string(format.name) +
                                      "Level" + std::to_string(level);
        runner.Check(suite, case_name, result.ok(), result.error);
      }
    }
  }

  runner.ReportSuite(suite, cases_before, failures_before);
}

void TestAllPredictorsAndWidths(TestRunner& runner) {
  const std::string suite = "TestAllPredictorsAndWidths";
  const size_t cases_before = runner.total_cases;
  const size_t failures_before = runner.total_failures;
  constexpr size_t kHeight = 5;
  static constexpr size_t kWidths[] = {1, 3, 4, 7, 8, 9, 16, 17, 32, 33};
  static constexpr int kPredictors[] = {
      FPNGE_PREDICTOR_FIXED_NOOP,  FPNGE_PREDICTOR_FIXED_SUB,
      FPNGE_PREDICTOR_FIXED_TOP,   FPNGE_PREDICTOR_FIXED_AVG,
      FPNGE_PREDICTOR_FIXED_PAETH, FPNGE_PREDICTOR_APPROX,
      FPNGE_PREDICTOR_BEST,
  };

  for (const size_t bytes_per_channel : {size_t{1}, size_t{2}}) {
    for (const ColorFormat& format : kAllColorFormats) {
      for (const size_t width : kWidths) {
        const size_t row_stride =
            width * format.num_channels * bytes_per_channel + (width % 4) * 5;
        const std::vector<uint8_t> pixels = MakeGradientImage(
            width, kHeight, bytes_per_channel, format.num_channels, row_stride,
            /*padding_byte=*/0xA5);

        for (const int predictor : kPredictors) {
          FPNGEOptions options;
          FPNGEFillOptions(&options, FPNGE_COMPRESS_LEVEL_DEFAULT,
                           FPNGE_CICP_NONE);
          options.predictor = static_cast<char>(predictor);
          options.channel_order = format.channel_order;

          const EncodeDecodeResult result = EncodeAndDecodePng({
              .bytes_per_channel = bytes_per_channel,
              .num_channels = format.num_channels,
              .raw_pixels = pixels,
              .width = width,
              .height = kHeight,
              .row_stride = row_stride,
              .options = &options,
          });
          const std::string case_name = std::to_string(bytes_per_channel * 8) +
                                        "Bit" + std::string(format.name) +
                                        "Width" + std::to_string(width) +
                                        PredictorName(predictor);
          runner.Check(suite, case_name, result.ok(), result.error);
        }
      }
    }
  }

  runner.ReportSuite(suite, cases_before, failures_before);
}

void TestHuffmanSampleAndHeight(TestRunner& runner) {
  const std::string suite = "TestHuffmanSampleAndHeight";
  const size_t cases_before = runner.total_cases;
  const size_t failures_before = runner.total_failures;
  constexpr size_t kWidth = 16;
  constexpr size_t kNumChannels = 4;
  constexpr size_t kBytesPerChannel = 1;
  const size_t row_stride = kWidth * kNumChannels;
  static constexpr size_t kHeights[] = {1, 2, 3, 4, 5, 16};
  static constexpr int kHuffmanSamples[] = {0, 1, 23, 64, 127};

  for (const size_t height : kHeights) {
    const std::vector<uint8_t> pixels = MakeGradientImage(
        kWidth, height, kBytesPerChannel, kNumChannels, row_stride);

    for (const int huffman_sample : kHuffmanSamples) {
      FPNGEOptions options;
      FPNGEFillOptions(&options, FPNGE_COMPRESS_LEVEL_DEFAULT, FPNGE_CICP_NONE);
      options.huffman_sample = static_cast<char>(huffman_sample);

      const EncodeDecodeResult result = EncodeAndDecodePng({
          .bytes_per_channel = kBytesPerChannel,
          .num_channels = kNumChannels,
          .raw_pixels = pixels,
          .width = kWidth,
          .height = height,
          .options = &options,
      });
      const std::string case_name = "Height" + std::to_string(height) +
                                    "Sample" + std::to_string(huffman_sample);
      runner.Check(suite, case_name, result.ok(), result.error);
    }
  }

  runner.ReportSuite(suite, cases_before, failures_before);
}

void TestTerminalPngTestdata(TestRunner& runner,
                             const char* terminal_png_path_arg) {
  const std::string suite = "TestTerminalPngTestdata";
  const size_t cases_before = runner.total_cases;
  const size_t failures_before = runner.total_failures;

  const std::string opened_path = terminal_png_path_arg != nullptr
                                      ? terminal_png_path_arg
                                      : "testdata/terminal.png";
  std::ifstream input(opened_path, std::ios::binary);
  if (!input.is_open()) {
    runner.Check(suite, "LoadFile", false, "Failed to open " + opened_path);
    runner.ReportSuite(suite, cases_before, failures_before);
    return;
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  if (input.bad()) {
    runner.Check(suite, "LoadFile", false, "Failed to read " + opened_path);
    runner.ReportSuite(suite, cases_before, failures_before);
    return;
  }
  const std::string png_bytes = buffer.str();

  std::vector<unsigned char> rgba_pixels;
  unsigned int width = 0;
  unsigned int height = 0;
  const unsigned int decode_error =
      lodepng::decode(rgba_pixels, width, height,
                      reinterpret_cast<const unsigned char*>(png_bytes.data()),
                      png_bytes.size(), LCT_RGBA, 8);
  if (decode_error != 0) {
    runner.Check(suite, "DecodeInput", false,
                 std::string("LodePNG decode failed for ") + opened_path +
                     ": " + lodepng_error_text(decode_error));
    runner.ReportSuite(suite, cases_before, failures_before);
    return;
  }

  const std::vector<uint8_t> input_pixels(rgba_pixels.begin(),
                                          rgba_pixels.end());
  for (int level = 0; level <= 5; ++level) {
    FPNGEOptions options;
    FPNGEFillOptions(&options, level, FPNGE_CICP_NONE);

    const EncodeDecodeResult result = EncodeAndDecodePng({
        .bytes_per_channel = 1,
        .num_channels = 4,
        .raw_pixels = input_pixels,
        .width = width,
        .height = height,
        .options = &options,
    });
    runner.Check(suite, "Level" + std::to_string(level), result.ok(),
                 result.error);
  }

  runner.ReportSuite(suite, cases_before, failures_before);
}

void TestCustomRowStrideIgnoresPaddingBytes(TestRunner& runner) {
  const std::string suite = "TestCustomRowStrideIgnoresPaddingBytes";
  const size_t cases_before = runner.total_cases;
  const size_t failures_before = runner.total_failures;
  constexpr size_t kWidth = 13;
  constexpr size_t kHeight = 4;
  constexpr size_t kBytesPerChannel = 1;
  constexpr size_t kNumChannels = 3;
  constexpr size_t kBytesPerLine = kWidth * kNumChannels;
  constexpr size_t kRowStride = kBytesPerLine + 37;

  const std::vector<uint8_t> raw_pixels =
      MakeGradientImage(kWidth, kHeight, kBytesPerChannel, kNumChannels,
                        kRowStride, /*padding_byte=*/0xA5);

  const EncodeDecodeResult result = EncodeAndDecodePng({
      .bytes_per_channel = kBytesPerChannel,
      .num_channels = kNumChannels,
      .raw_pixels = raw_pixels,
      .width = kWidth,
      .height = kHeight,
      .row_stride = kRowStride,
  });
  runner.Check(suite, "RoundTrip", result.ok(), result.error);
  runner.ReportSuite(suite, cases_before, failures_before);
}

void TestCicpPqColorspaceWritesCicpChunk(TestRunner& runner) {
  const std::string suite = "TestCicpPqColorspaceWritesCicpChunk";
  const size_t cases_before = runner.total_cases;
  const size_t failures_before = runner.total_failures;
  constexpr size_t kWidth = 8;
  constexpr size_t kHeight = 8;
  constexpr size_t kNumChannels = 3;
  const size_t row_stride = kWidth * kNumChannels;
  const std::vector<uint8_t> pixels =
      MakeGradientImage(kWidth, kHeight, 1, kNumChannels, row_stride);

  FPNGEOptions options;
  FPNGEFillOptions(&options, FPNGE_COMPRESS_LEVEL_DEFAULT, FPNGE_CICP_PQ);

  const EncodeDecodeResult result = EncodeAndDecodePng({
      .bytes_per_channel = 1,
      .num_channels = kNumChannels,
      .raw_pixels = pixels,
      .width = kWidth,
      .height = kHeight,
      .options = &options,
  });
  if (!result.ok()) {
    runner.Check(suite, "RoundTrip", false, result.error);
    runner.ReportSuite(suite, cases_before, failures_before);
    return;
  }

  const std::vector<PngChunk> expected_chunks = {
      PngChunk{"cICP", std::string("\x09\x10\x00\x01", 4)},
  };
  const bool chunks_match = result.decoded->ancillary_chunks == expected_chunks;
  runner.Check(suite, "CicpChunk", chunks_match,
               "Ancillary chunk mismatch: got " +
                   FormatChunkList(result.decoded->ancillary_chunks) +
                   ", expected " + FormatChunkList(expected_chunks));
  runner.ReportSuite(suite, cases_before, failures_before);
}

void TestAdditionalChunksArePreservedInOrder(TestRunner& runner) {
  const std::string suite = "TestAdditionalChunksArePreservedInOrder";
  const size_t cases_before = runner.total_cases;
  const size_t failures_before = runner.total_failures;
  constexpr size_t kWidth = 8;
  constexpr size_t kHeight = 8;
  constexpr size_t kNumChannels = 3;
  const size_t row_stride = kWidth * kNumChannels;
  const std::vector<uint8_t> pixels =
      MakeGradientImage(kWidth, kHeight, 1, kNumChannels, row_stride);

  const std::string text_payload("Author\0fpnge_test", 17);
  const std::string custom_payload("\x01\x02\x03\x04\x05\x06\x07\x08", 8);
  const std::string unaligned_payload = "abc";
  const FPNGEAdditionalChunk chunks[] = {
      {{'t', 'E', 'X', 't'},
       text_payload.data(),
       static_cast<int>(text_payload.size())},
      {{'f', 'p', 'N', 'g'},
       custom_payload.data(),
       static_cast<int>(custom_payload.size())},
      {{'u', 'n', 'A', 'l'},
       unaligned_payload.data(),
       static_cast<int>(unaligned_payload.size())},
      {{'e', 'm', 'P', 't'}, nullptr, 0},
  };

  FPNGEOptions options;
  FPNGEFillOptions(&options, FPNGE_COMPRESS_LEVEL_DEFAULT, FPNGE_CICP_NONE);
  options.num_additional_chunks = static_cast<int>(std::size(chunks));
  options.additional_chunks = chunks;

  const EncodeDecodeResult result = EncodeAndDecodePng({
      .bytes_per_channel = 1,
      .num_channels = kNumChannels,
      .raw_pixels = pixels,
      .width = kWidth,
      .height = kHeight,
      .options = &options,
  });
  if (!result.ok()) {
    runner.Check(suite, "RoundTrip", false, result.error);
    runner.ReportSuite(suite, cases_before, failures_before);
    return;
  }

  const std::vector<PngChunk> expected_chunks = {
      PngChunk{"tEXt", text_payload},
      PngChunk{"fpNg", custom_payload},
      PngChunk{"unAl", unaligned_payload},
      PngChunk{"emPt", ""},
  };
  const bool chunks_match = result.decoded->ancillary_chunks == expected_chunks;
  runner.Check(suite, "PreservedInOrder", chunks_match,
               "Ancillary chunk mismatch: got " +
                   FormatChunkList(result.decoded->ancillary_chunks) +
                   ", expected " + FormatChunkList(expected_chunks));
  runner.ReportSuite(suite, cases_before, failures_before);
}

void TestLongZeroRunsAndWideRowAdlerFlush(TestRunner& runner) {
  const std::string suite = "TestLongZeroRunsAndWideRowAdlerFlush";
  const size_t cases_before = runner.total_cases;
  const size_t failures_before = runner.total_failures;
  constexpr size_t kWidth = 2048;
  constexpr size_t kHeight = 2;
  constexpr size_t kNumChannels = 4;
  const std::vector<uint8_t> raw_pixels = MakeWideZeroRunImage(kWidth, kHeight);

  const EncodeDecodeResult result = EncodeAndDecodePng({
      .bytes_per_channel = 1,
      .num_channels = kNumChannels,
      .raw_pixels = raw_pixels,
      .width = kWidth,
      .height = kHeight,
  });
  runner.Check(suite, "RoundTrip", result.ok(), result.error);
  runner.ReportSuite(suite, cases_before, failures_before);
}

void TestSmallResidualsShortBitWriterPath(TestRunner& runner) {
  const std::string suite = "TestSmallResidualsShortBitWriterPath";
  const size_t cases_before = runner.total_cases;
  const size_t failures_before = runner.total_failures;
  constexpr size_t kWidth = 128;
  constexpr size_t kHeight = 8;
  constexpr size_t kNumChannels = 4;
  const std::vector<uint8_t> raw_pixels =
      MakeSmallResidualImage(kWidth, kHeight);

  const EncodeDecodeResult result = EncodeAndDecodePng({
      .bytes_per_channel = 1,
      .num_channels = kNumChannels,
      .raw_pixels = raw_pixels,
      .width = kWidth,
      .height = kHeight,
  });
  runner.Check(suite, "RoundTrip", result.ok(), result.error);
  runner.ReportSuite(suite, cases_before, failures_before);
}

}  // namespace
}  // namespace fpnge_testing

int main(int argc, char** argv) {
  fpnge_testing::TestRunner runner;
  const char* terminal_png_path = argc > 1 ? argv[1] : nullptr;

  fpnge_testing::TestDefaultOptionsAllFormats(runner);
  fpnge_testing::TestAllFormatsAndLevels(runner);
  fpnge_testing::TestAllPredictorsAndWidths(runner);
  fpnge_testing::TestHuffmanSampleAndHeight(runner);
  fpnge_testing::TestTerminalPngTestdata(runner, terminal_png_path);
  fpnge_testing::TestCustomRowStrideIgnoresPaddingBytes(runner);
  fpnge_testing::TestCicpPqColorspaceWritesCicpChunk(runner);
  fpnge_testing::TestAdditionalChunksArePreservedInOrder(runner);
  fpnge_testing::TestLongZeroRunsAndWideRowAdlerFlush(runner);
  fpnge_testing::TestSmallResidualsShortBitWriterPath(runner);

  std::printf("%zu cases, %zu failures\n", runner.total_cases,
              runner.total_failures);
  return runner.total_failures == 0 ? 0 : 1;
}
