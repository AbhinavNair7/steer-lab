import { Suspense } from "react";
import { connection } from "next/server";
import TextWorkbench from "./workbench";

async function LocalWorkbench() {
  await connection();
  return (
    <TextWorkbench
      engineUrl={process.env.STEER_WS_URL || "ws://127.0.0.1:8000/ws"}
    />
  );
}

export default function Home() {
  return (
    <Suspense
      fallback={
        <main>
          <h1>
            Change one setting.
            <br />
            Compare the text.
          </h1>
          <p>Loading the local text workbench…</p>
        </main>
      }
    >
      <LocalWorkbench />
    </Suspense>
  );
}
