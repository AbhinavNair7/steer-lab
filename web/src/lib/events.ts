import Ajv from "ajv/dist/2020";
import schema from "./server.schema.json";
import type { ServerEvent } from "./protocol";

const validate = new Ajv({ strict: false }).compile<ServerEvent>(schema);

export function decodeEvent(raw: string): ServerEvent {
  const value: unknown = JSON.parse(raw);
  if (!validate(value))
    throw new Error("The local engine sent an invalid event.");
  return value;
}
