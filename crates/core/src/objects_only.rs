//! Reads a struct from an object only.
//!
//! The `Deserialize` that serde derives for a struct also accepts an array,
//! taking the fields in the order they are declared. In a request that is
//! never meant: an array given where the object belongs would fill the first
//! fields and leave the rest at their defaults, and the caller would get an
//! answer to a question not asked. [`ObjectsOnly`] wraps any deserializer and
//! refuses it, at every depth. Everything else passes through unchanged.
//!
//! What serde buffers before it knows the type -- the variants of a `tag`ged
//! or `untagged` enum, a `flatten`ed field -- is out of reach.

use std::fmt;

use serde::de::{
    DeserializeSeed, Deserializer, EnumAccess, Error, MapAccess, SeqAccess, Unexpected,
    VariantAccess, Visitor,
};

/// A deserializer, or one of the parts it hands out, that reads structs from
/// objects only.
pub(crate) struct ObjectsOnly<T>(pub T);

/// A visitor whose parts are wrapped in turn. `object`: it is a struct's, so a
/// sequence is refused.
struct Parts<V> {
    visitor: V,
    object: bool,
}

fn parts<V>(visitor: V) -> Parts<V> {
    Parts {
        visitor,
        object: false,
    }
}

macro_rules! pass {
    ($($method:ident)*) => {$(
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
            self.0.$method(parts(visitor))
        }
    )*};
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for ObjectsOnly<D> {
    type Error = D::Error;

    pass! {
        deserialize_any deserialize_bool deserialize_i8 deserialize_i16 deserialize_i32
        deserialize_i64 deserialize_i128 deserialize_u8 deserialize_u16 deserialize_u32
        deserialize_u64 deserialize_u128 deserialize_f32 deserialize_f64 deserialize_char
        deserialize_str deserialize_string deserialize_bytes deserialize_byte_buf
        deserialize_option deserialize_unit deserialize_seq deserialize_map
        deserialize_identifier deserialize_ignored_any
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        let object = Parts {
            visitor,
            object: true,
        };
        self.0.deserialize_struct(name, fields, object)
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_unit_struct(name, parts(visitor))
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_newtype_struct(name, parts(visitor))
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_tuple(len, parts(visitor))
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_tuple_struct(name, len, parts(visitor))
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_enum(name, variants, parts(visitor))
    }

    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

macro_rules! visit {
    ($($method:ident: $type:ty),* $(,)?) => {$(
        fn $method<E: Error>(self, value: $type) -> Result<V::Value, E> {
            self.visitor.$method(value)
        }
    )*};
}

impl<'de, V: Visitor<'de>> Visitor<'de> for Parts<V> {
    type Value = V::Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.visitor.expecting(f)
    }

    visit! {
        visit_bool: bool, visit_i8: i8, visit_i16: i16, visit_i32: i32, visit_i64: i64,
        visit_i128: i128, visit_u8: u8, visit_u16: u16, visit_u32: u32, visit_u64: u64,
        visit_u128: u128, visit_f32: f32, visit_f64: f64, visit_char: char, visit_str: &str,
        visit_borrowed_str: &'de str, visit_string: String, visit_bytes: &[u8],
        visit_borrowed_bytes: &'de [u8], visit_byte_buf: Vec<u8>,
    }

    fn visit_none<E: Error>(self) -> Result<V::Value, E> {
        self.visitor.visit_none()
    }

    fn visit_unit<E: Error>(self) -> Result<V::Value, E> {
        self.visitor.visit_unit()
    }

    fn visit_some<D: Deserializer<'de>>(self, inner: D) -> Result<V::Value, D::Error> {
        self.visitor.visit_some(ObjectsOnly(inner))
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, inner: D) -> Result<V::Value, D::Error> {
        self.visitor.visit_newtype_struct(ObjectsOnly(inner))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<V::Value, A::Error> {
        if self.object {
            return Err(A::Error::invalid_type(Unexpected::Seq, &"an object"));
        }
        self.visitor.visit_seq(ObjectsOnly(seq))
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<V::Value, A::Error> {
        self.visitor.visit_map(ObjectsOnly(map))
    }

    fn visit_enum<A: EnumAccess<'de>>(self, variant: A) -> Result<V::Value, A::Error> {
        self.visitor.visit_enum(ObjectsOnly(variant))
    }
}

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for ObjectsOnly<S> {
    type Value = S::Value;

    fn deserialize<D: Deserializer<'de>>(self, inner: D) -> Result<S::Value, D::Error> {
        self.0.deserialize(ObjectsOnly(inner))
    }
}

impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for ObjectsOnly<A> {
    type Error = A::Error;

    fn next_element_seed<S: DeserializeSeed<'de>>(
        &mut self,
        seed: S,
    ) -> Result<Option<S::Value>, A::Error> {
        self.0.next_element_seed(ObjectsOnly(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

impl<'de, A: MapAccess<'de>> MapAccess<'de> for ObjectsOnly<A> {
    type Error = A::Error;

    fn next_key_seed<S: DeserializeSeed<'de>>(
        &mut self,
        seed: S,
    ) -> Result<Option<S::Value>, A::Error> {
        self.0.next_key_seed(seed)
    }

    fn next_value_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<S::Value, A::Error> {
        self.0.next_value_seed(ObjectsOnly(seed))
    }

    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

impl<'de, A: EnumAccess<'de>> EnumAccess<'de> for ObjectsOnly<A> {
    type Error = A::Error;
    type Variant = ObjectsOnly<A::Variant>;

    fn variant_seed<S: DeserializeSeed<'de>>(
        self,
        seed: S,
    ) -> Result<(S::Value, Self::Variant), A::Error> {
        let (value, variant) = self.0.variant_seed(seed)?;
        Ok((value, ObjectsOnly(variant)))
    }
}

impl<'de, A: VariantAccess<'de>> VariantAccess<'de> for ObjectsOnly<A> {
    type Error = A::Error;

    fn unit_variant(self) -> Result<(), A::Error> {
        self.0.unit_variant()
    }

    fn newtype_variant_seed<S: DeserializeSeed<'de>>(self, seed: S) -> Result<S::Value, A::Error> {
        self.0.newtype_variant_seed(ObjectsOnly(seed))
    }

    fn tuple_variant<V: Visitor<'de>>(self, len: usize, visitor: V) -> Result<V::Value, A::Error> {
        self.0.tuple_variant(len, parts(visitor))
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, A::Error> {
        let object = Parts {
            visitor,
            object: true,
        };
        self.0.struct_variant(fields, object)
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;
    use serde_json::{json, Value};

    use super::ObjectsOnly;

    #[derive(Debug, PartialEq, Deserialize)]
    struct Point {
        x: f64,
        #[serde(default)]
        y: f64,
    }

    #[derive(Debug, PartialEq, Deserialize)]
    enum Shape {
        Empty,
        At(Point),
        Box { low: Point, size: (f64, f64) },
    }

    #[derive(Debug, PartialEq, Deserialize)]
    struct Request {
        points: Vec<Point>,
        #[serde(default)]
        origin: Option<Point>,
        #[serde(default)]
        named: std::collections::BTreeMap<String, Point>,
        #[serde(default)]
        shapes: Vec<Shape>,
    }

    fn read<'de, T: Deserialize<'de>>(value: Value) -> Result<T, String> {
        T::deserialize(ObjectsOnly(value)).map_err(|e| e.to_string())
    }

    #[test]
    fn an_array_is_not_a_struct_at_any_depth() {
        for value in [
            json!([[{ "x": 1.0 }]]),
            json!({ "points": [[1.0, 2.0]] }),
            json!({ "points": [], "origin": [1.0] }),
            json!({ "points": [], "named": { "a": [1.0] } }),
            json!({ "points": [], "shapes": [{ "At": [1.0] }] }),
        ] {
            // What the derived implementation does by itself.
            assert!(Request::deserialize(value.clone()).is_ok(), "{value}");
            let refused = read::<Request>(value.clone()).expect_err("an array");
            assert!(
                refused.contains("invalid type: sequence, expected an object"),
                "{value}: {refused}"
            );
            // The same from text.
            let text = value.to_string();
            let mut from_text = serde_json::Deserializer::from_str(&text);
            assert!(Request::deserialize(ObjectsOnly(&mut from_text)).is_err());
        }
    }

    #[test]
    fn everything_else_reads_as_before() {
        let value = json!({
            "points": [{ "x": 1.0, "y": 2.0 }, { "x": 3 }],
            "origin": null,
            "named": { "a": { "x": -1.5 } },
            "shapes": ["Empty", { "At": { "x": 1.0 } }, { "Box": { "low": { "x": 0.0 }, "size": [1.0, 2.0] } }],
        });
        assert_eq!(
            read::<Request>(value.clone()),
            Request::deserialize(value).map_err(|e| e.to_string())
        );
        for wrong in [
            json!({ "points": [{ "x": "1" }] }),
            json!({ "points": 3 }),
            json!({ "origin": null }),
            json!(null),
        ] {
            assert_eq!(
                read::<Request>(wrong.clone()),
                Request::deserialize(wrong).map_err(|e| e.to_string())
            );
        }
    }
}
