#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "yyjson.hpp"
#include "snappy.h"
#include "miniz.hpp"

namespace duckdb {
namespace iceberg {
namespace manifest_detail {
using namespace duckdb_yyjson;
using Document = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;
using Mutable = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>;

inline void Require(bool ok, const char *reason) {
	if (!ok) {
		throw std::runtime_error(reason);
	}
}

inline Document Parse(const std::string &json) {
	Document doc(yyjson_read(json.data(), json.size(), 0), yyjson_doc_free);
	Require(doc != nullptr, "invalid JSON");
	return doc;
}

struct Cursor {
	const char *ptr;
	size_t left;

	explicit Cursor(const std::string &data) : ptr(data.data()), left(data.size()) {
	}

	const char *Take(size_t size) {
		Require(size <= left, "truncated Avro data");
		const char *start = ptr;
		ptr += size;
		left -= size;
		return start;
	}

	int64_t Long() {
		uint64_t bits = 0;
		for (unsigned shift = 0; shift < 64; shift += 7) {
			const auto byte = static_cast<unsigned char>(*Take(1));
			Require(shift < 63 || byte <= 1, "Avro integer overflow");
			bits |= uint64_t(byte & 127) << shift;
			if (byte < 128) {
				return static_cast<int64_t>(bits >> 1) ^ -static_cast<int64_t>(bits & 1);
			}
		}
		throw std::runtime_error("invalid Avro integer");
	}

	size_t Size() {
		const auto size = Long();
		Require(size >= 0 && uint64_t(size) <= left, "invalid Avro length");
		return static_cast<size_t>(size);
	}

	std::string Bytes() {
		const size_t size = Size();
		return std::string(Take(size), size);
	}

	template <class Function>
	void Collection(Function item) {
		while (int64_t count = Long()) {
			const bool sized = count < 0;
			size_t remaining = 0;
			if (sized) {
				Require(count != INT64_MIN, "invalid Avro collection count");
				count = -count;
				const auto size = Size();
				remaining = left - size;
			}
			while (count-- > 0) {
				item();
			}
			Require(!sized || left == remaining, "Avro collection size mismatch");
		}
	}

	template <class Number, class Bits>
	Number Floating() {
		const auto bytes = reinterpret_cast<const unsigned char *>(Take(sizeof(Number)));
		Bits bits = 0;
		for (size_t index = 0; index < sizeof(Number); ++index) {
			bits |= Bits(bytes[index]) << (8 * index);
		}
		Number result;
		std::memcpy(&result, &bits, sizeof(result));
		return result;
	}
};

inline std::string Decompress(const std::string &codec, const std::string &block) {
	using namespace duckdb_miniz;
	const size_t limit = 256U << 20;
	std::string output;
	if (codec == "snappy") {
		Require(block.size() >= 4, "missing Avro Snappy CRC");
		const size_t size = block.size() - 4;
		size_t length = 0;
		Require(duckdb_snappy::GetUncompressedLength(block.data(), size, &length) && length <= limit,
		        "invalid or oversized Snappy block");
		output.resize(length ? length : 1);
		Require(duckdb_snappy::RawUncompress(block.data(), size, &output[0]), "invalid Snappy data");
		output.resize(length);
		uint32_t checksum = 0;
		for (size_t index = size; index < block.size(); ++index) {
			checksum = (checksum << 8) | static_cast<unsigned char>(block[index]);
		}
		Require(mz_crc32(0, reinterpret_cast<const unsigned char *>(output.data()), length) == checksum,
		        "Avro Snappy CRC mismatch");
		return output;
	}
	mz_stream stream;
	std::memset(&stream, 0, sizeof(stream));
	Require(block.size() <= std::numeric_limits<unsigned>::max(), "oversized deflate input");
	Require(mz_inflateInit2(&stream, -15) == MZ_OK, "cannot initialize raw deflate");
	std::unique_ptr<mz_stream, decltype(&mz_inflateEnd)> cleanup(&stream, mz_inflateEnd);
	stream.next_in = reinterpret_cast<const unsigned char *>(block.data());
	stream.avail_in = static_cast<unsigned>(block.size());
	unsigned char buffer[32768];
	for (;;) {
		stream.next_out = buffer;
		stream.avail_out = sizeof(buffer);
		const auto status = mz_inflate(&stream, MZ_NO_FLUSH);
		const size_t produced = sizeof(buffer) - stream.avail_out;
		Require(produced <= limit - output.size(), "oversized deflate output");
		output.append(reinterpret_cast<const char *>(buffer), produced);
		if (status == MZ_STREAM_END) {
			return output;
		}
		Require(status == MZ_OK && produced, "invalid Avro deflate data");
	}
}

inline std::string Text(yyjson_val *value) {
	Require(yyjson_is_str(value), "expected Avro schema string");
	return std::string(yyjson_get_str(value), yyjson_get_len(value));
}

struct Decoder {
	yyjson_mut_doc *doc;
	std::unordered_map<std::string, yyjson_val *> names;
	size_t budget = 16000000;

	explicit Decoder(yyjson_mut_doc *target) : doc(target) {
	}

	static std::string FullName(const std::string &name, const std::string &ns) {
		if (name.find('.') != std::string::npos || ns.empty()) return name;
		return ns + "." + name;
	}

	void Index(yyjson_val *schema, unsigned depth = 0, const std::string &enclosing_ns = "") {
		Require(schema && depth < 100, "invalid or deeply nested Avro schema");
		if (yyjson_is_arr(schema)) {
			size_t index, count;
			yyjson_val *branch;
			yyjson_arr_foreach(schema, index, count, branch) {
				Index(branch, depth + 1, enclosing_ns);
			}
			return;
		}
		if (yyjson_is_str(schema)) {
			return;
		}
		auto type = yyjson_obj_get(schema, "type");
		if (!yyjson_is_str(type)) {
			Index(type, depth + 1, enclosing_ns);
			return;
		}
		const auto kind = Text(type);
		std::string current_ns = enclosing_ns;
		if (kind == "record" || kind == "fixed" || kind == "enum") {
			const auto name = Text(yyjson_obj_get(schema, "name"));
			auto ns_val = yyjson_obj_get(schema, "namespace");
			if (yyjson_is_str(ns_val)) {
				current_ns = Text(ns_val);
			} else if (name.find('.') != std::string::npos) {
				current_ns = name.substr(0, name.rfind('.'));
			}
			const auto full = FullName(name, current_ns);
			Require(names.emplace(full, schema).second, "duplicate Avro type name");
			if (full != name) names.emplace(name, schema);
		}
		if (kind == "record") {
			auto fields = yyjson_obj_get(schema, "fields");
			Require(yyjson_is_arr(fields), "missing Avro fields");
			size_t index, count;
			yyjson_val *field;
			yyjson_arr_foreach(fields, index, count, field) {
				Index(yyjson_obj_get(field, "type"), depth + 1, current_ns);
			}
		} else if (kind == "array" || kind == "map") {
			Index(yyjson_obj_get(schema, kind == "map" ? "values" : "items"), depth + 1, current_ns);
		}
	}

	yyjson_mut_val *Decode(Cursor &input, yyjson_val *schema, unsigned depth = 0,
	                       const std::string &enclosing_ns = "") {
		Require(depth < 100 && budget > 0, "Avro nesting or value limit exceeded");
		--budget;
		if (yyjson_is_arr(schema)) {
			const auto branch = yyjson_arr_get(schema, static_cast<size_t>(input.Long()));
			Require(branch != nullptr, "invalid Avro union branch");
			return Decode(input, branch, depth + 1, enclosing_ns);
		}
		auto type = yyjson_is_obj(schema) ? yyjson_obj_get(schema, "type") : schema;
		if (!yyjson_is_str(type)) {
			return Decode(input, type, depth + 1, enclosing_ns);
		}
		const auto kind = Text(type);
		if (kind == "null") {
			return yyjson_mut_null(doc);
		}
		if (kind == "boolean") {
			const auto flag = static_cast<unsigned char>(*input.Take(1));
			Require(flag <= 1, "invalid Avro boolean");
			return yyjson_mut_bool(doc, flag != 0);
		}
		if (kind == "int" || kind == "long") {
			const auto number = input.Long();
			Require(kind == "long" || (number >= INT32_MIN && number <= INT32_MAX), "Avro int overflow");
			return yyjson_mut_sint(doc, number);
		}
		if (kind == "double" || kind == "float") {
			const double value = kind == "double" ? input.Floating<double, uint64_t>() : input.Floating<float, uint32_t>();
			return yyjson_mut_real(doc, value);
		}
		if (kind == "bytes" || kind == "string" || kind == "fixed") {
			auto size = yyjson_obj_get(schema, "size");
			Require(kind != "fixed" || yyjson_is_uint(size), "invalid Avro fixed size");
			const size_t length = kind == "fixed" ? yyjson_get_uint(size) : input.Size();
			return yyjson_mut_strncpy(doc, input.Take(length), length);
		}
		if (kind == "enum") {
			auto symbols = yyjson_obj_get(schema, "symbols");
			const auto symbol = Text(yyjson_arr_get(symbols, static_cast<size_t>(input.Long())));
			return yyjson_mut_strncpy(doc, symbol.data(), symbol.size());
		}
		if (kind == "record") {
			std::string rec_ns = enclosing_ns;
			auto ns_val = yyjson_obj_get(schema, "namespace");
			if (yyjson_is_str(ns_val)) rec_ns = Text(ns_val);
			auto record = yyjson_mut_obj(doc);
			auto fields = yyjson_obj_get(schema, "fields");
			Require(yyjson_is_arr(fields), "invalid Avro record");
			size_t index, count;
			yyjson_val *field;
			yyjson_arr_foreach(fields, index, count, field) {
				const auto key = Text(yyjson_obj_get(field, "name"));
				auto value = Decode(input, yyjson_obj_get(field, "type"), depth + 1, rec_ns);
				Require(yyjson_mut_obj_add(record, yyjson_mut_strncpy(doc, key.data(), key.size()), value),
				        "cannot append Avro field");
			}
			return record;
		}
		if (kind == "array" || kind == "map") {
			const bool map = kind == "map";
			auto items = yyjson_obj_get(schema, map ? "values" : "items");
			auto result = map ? yyjson_mut_obj(doc) : yyjson_mut_arr(doc);
			input.Collection([&]() {
				if (map) {
					const auto key = input.Bytes();
					auto value = Decode(input, items, depth + 1, enclosing_ns);
					Require(yyjson_mut_obj_add(result, yyjson_mut_strncpy(doc, key.data(), key.size()), value),
					        "cannot append Avro map item");
				} else {
					Require(yyjson_mut_arr_append(result, Decode(input, items, depth + 1, enclosing_ns)), "cannot append Avro item");
				}
			});
			return result;
		}
		auto found = names.find(FullName(kind, enclosing_ns));
		if (found == names.end()) found = names.find(kind);
		Require(found != names.end(), "unknown Avro type");
		return Decode(input, found->second, depth + 1, enclosing_ns);
	}
};

inline Document ReadContainer(const std::string &data) {
	Cursor file(data);
	file.Take(4);
	std::string codec = "null", schema_json;
	file.Collection([&]() {
		const auto key = file.Bytes();
		const auto value = file.Bytes();
		if (key == "avro.schema") {
			schema_json = value;
		} else if (key == "avro.codec") {
			codec = value;
		}
	});
	Require(codec == "null" || codec == "deflate" || codec == "snappy", "unsupported Avro codec");
	const auto marker = file.Take(16);
	auto schema = Parse(schema_json);
	auto root = yyjson_doc_get_root(schema.get());
	Mutable target(yyjson_mut_doc_new(nullptr), yyjson_mut_doc_free);
	Require(target != nullptr, "cannot allocate Avro document");
	auto records = yyjson_mut_arr(target.get());
	Require(records != nullptr, "cannot allocate Avro array");
	yyjson_mut_doc_set_root(target.get(), records);
	Decoder decoder(target.get());
	decoder.Index(root);
	while (file.left) {
		auto count = file.Long();
		Require(count > 0, "invalid Avro record count");
		auto block = file.Bytes();
		Require(std::memcmp(marker, file.Take(16), 16) == 0, "Avro sync marker mismatch");
		if (codec != "null") {
			block = Decompress(codec, block);
		}
		Cursor input(block);
		while (count-- > 0) {
			Require(yyjson_mut_arr_append(records, decoder.Decode(input, root)), "cannot append Avro record");
		}
		Require(input.left == 0, "trailing Avro record data");
	}
	Document result(yyjson_mut_doc_imut_copy(target.get(), nullptr), yyjson_doc_free);
	Require(result != nullptr, "cannot copy Avro document");
	return result;
}
} // namespace manifest_detail

inline manifest_detail::Document ReadDocument(const std::string &path, bool *is_container = nullptr) {
	try {
		std::ifstream file(path.c_str(), std::ios::binary | std::ios::ate);
		const std::streamoff size = file.tellg();
		manifest_detail::Require(size > 0, "cannot open document or empty file");
		std::string data(static_cast<size_t>(size), '\0');
		file.seekg(0);
		manifest_detail::Require(bool(file.read(&data[0], size)), "incomplete document read");
		const bool container = data.compare(0, 4, "Obj\x01") == 0;
		if (is_container) {
			*is_container = container;
		}
		return container ? manifest_detail::ReadContainer(data) : manifest_detail::Parse(data);
	} catch (const std::runtime_error &error) {
		throw std::runtime_error("Iceberg document " + path + ": " + error.what());
	}
}
} // namespace iceberg
} // namespace duckdb
